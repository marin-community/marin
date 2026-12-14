# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for bucket-routed filesystems: which backend a URL resolves to, and the
endpoint and credentials it is built with."""

import http.server
import json
import os
import sys
import threading
from datetime import UTC, datetime, timedelta

import botocore.session
import fsspec.config
import pytest
import rigging.filesystem.cluster_config as cluster_config
import s3fs
from botocore.exceptions import ClientError
from fsspec.implementations.local import LocalFileSystem
from rigging.cw_oidc import TemporaryS3Credentials, write_aws_credentials_file
from rigging.filesystem import s3_refresh
from rigging.filesystem.buckets import MissingCredentials, filesystem_for
from rigging.filesystem.cluster_config import StoreType, load_cluster_config, use_data_config
from rigging.filesystem.conditional_object import ConditionalWriteError, S3ConditionalObject
from rigging.filesystem.factory import filesystem
from rigging.filesystem.s3_compat import configure_coreweave_s3, polars_s3_storage_options, s3_credentials
from rigging.filesystem.storage_path import prefix_join
from rigging.secrets import AWS_CREDENTIALS_FILENAME, secret_file_contents, secret_file_environment
from rigging.timing import ExponentialBackoff

CLUSTER_YAML = """
data:
  scheme: s3
  region_buckets:
    na:          { bucket: marin-na, store: r2 }
    us-east-02a: { bucket: marin-cw, store: coreweave, signing_region: US-EAST-02A }
  stores:
    coreweave:
      endpoint: https://cwobject.example
      endpoint_env: CW_S3_ENDPOINT
      key_id_env: CW_KEY_ID
      key_secret_env: CW_KEY_SECRET
    r2:
      endpoint: https://r2.example
      endpoint_env: R2_S3_ENDPOINT
      key_id_env: R2_KEY_ID
      key_secret_env: R2_KEY_SECRET
"""


@pytest.fixture
def config(tmp_path, monkeypatch):
    """A two-backend cluster config, with each backend's credentials in the environment."""
    cluster_dir = tmp_path / "clusters"
    cluster_dir.mkdir()
    (cluster_dir / "test.yaml").write_text(CLUSTER_YAML)
    monkeypatch.setattr(cluster_config, "MARIN_CLUSTER_CONFIG_DIRS", (str(cluster_dir),))
    cluster_config.reset_data_config_cache()
    for name, value in [
        ("CW_KEY_ID", "cw-key"),
        ("CW_KEY_SECRET", "cw-secret"),
        ("R2_KEY_ID", "r2-key"),
        ("R2_KEY_SECRET", "r2-secret"),
    ]:
        monkeypatch.setenv(name, value)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "CW_S3_ENDPOINT", "R2_S3_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    with use_data_config(load_cluster_config("test")):
        yield
    cluster_config.reset_data_config_cache()


def test_native_storage_file_authenticates_bucket_routing_and_boto(config, tmp_path, monkeypatch):
    values = {"CW_KEY_ID": "storage-id", "CW_KEY_SECRET": "storage-secret"}
    for name, value in secret_file_contents(values, directory=tmp_path).items():
        (tmp_path / name).write_text(value)
    for name, value in secret_file_environment(values, directory=tmp_path).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("AWS_PROFILE", "default")
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    for name in ("CW_KEY_ID", "CW_KEY_SECRET", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    s3fs.S3FileSystem.clear_instance_cache()
    filesystem, _ = filesystem_for("s3://marin-cw/data")
    native = botocore.session.get_session().get_credentials().get_frozen_credentials()
    assert (filesystem.key, filesystem.secret) == (None, None)
    assert s3_credentials(StoreType.COREWEAVE) == ("storage-id", "storage-secret")
    assert (native.access_key, native.secret_key) == ("storage-id", "storage-secret")


def test_each_bucket_routes_to_its_own_backend(config, tmp_path):
    """The point of bucket routing: two s3:// backends live at once, with the endpoint,
    signing region, and keys each was declared with — and no environment mutation.

    CoreWeave routes on the bucket's own region; R2 rejects the AWS region scheme
    entirely. A bucket no config declares must not inherit either backend's endpoint,
    and local paths still fall through to the guarded factory.
    """
    cw_fs, cw_path = filesystem_for("s3://marin-cw/data/x.json")
    r2_fs, r2_path = filesystem_for("s3://marin-na/data/x.json")
    unknown_fs, unknown_path = filesystem_for("s3://not-a-marin-bucket/x")
    local_fs, local_path = filesystem_for(str(tmp_path / "x"))

    assert (cw_path, r2_path, unknown_path) == ("marin-cw/data/x.json", "marin-na/data/x.json", "not-a-marin-bucket/x")
    assert (cw_fs.key, cw_fs.endpoint_url, cw_fs.client_kwargs["region_name"]) == (
        "cw-key",
        "https://cwobject.example",
        "US-EAST-02A",
    )
    assert (r2_fs.key, r2_fs.endpoint_url, r2_fs.client_kwargs["region_name"]) == (
        "r2-key",
        "https://r2.example",
        "auto",
    )
    assert isinstance(unknown_fs, s3fs.S3FileSystem)
    assert unknown_fs.endpoint_url not in ("https://cwobject.example", "https://r2.example")
    assert isinstance(local_fs, LocalFileSystem)
    assert local_path == str(tmp_path / "x")


def test_credentials_come_from_the_variables_the_backend_declares(config, monkeypatch):
    """Namespaced keys first, then the generic AWS_* pair for a single-backend process;
    with neither, the error names the variables to set. The endpoint variable is how a
    pod reaches its node-local endpoint instead of the public one.
    """
    monkeypatch.setenv("CW_S3_ENDPOINT", "https://lota.internal")
    assert filesystem_for("s3://marin-cw/x")[0].endpoint_url == "https://lota.internal"

    monkeypatch.delenv("CW_KEY_ID")
    monkeypatch.delenv("CW_KEY_SECRET")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "generic-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "generic-secret")
    assert filesystem_for("s3://marin-cw/x")[0].key == "generic-key"

    monkeypatch.delenv("AWS_ACCESS_KEY_ID")
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY")
    s3fs.S3FileSystem.clear_instance_cache()
    with pytest.raises(MissingCredentials, match="CW_KEY_ID"):
        filesystem_for("s3://marin-cw/x")


def test_polars_options_carry_each_declared_stores_keys(config):
    """Polars gets the same per-store resolution as the routed filesystems; anything it
    cannot route — undeclared buckets, non-S3 URLs — returns ``{}`` so the client's own
    environment chain stays in charge.
    """
    assert polars_s3_storage_options("s3://marin-cw/data/run.parquet") == {
        "aws_access_key_id": "cw-key",
        "aws_secret_access_key": "cw-secret",
    }
    assert polars_s3_storage_options("s3://marin-na/data/run.parquet") == {
        "aws_access_key_id": "r2-key",
        "aws_secret_access_key": "r2-secret",
    }
    assert polars_s3_storage_options("s3://not-a-marin-bucket/run.parquet") == {}
    assert polars_s3_storage_options("gs://marin-us-central1/run.parquet") == {}
    assert polars_s3_storage_options("/tmp/run.parquet") == {}


def test_polars_options_resolve_file_delivered_pod_credentials(config, tmp_path, monkeypatch):
    """Iris task pods deliver submitted storage keys as named files under
    ``RIGGING_SECRETS_DIR`` with no storage environment variables.
    """
    secrets_dir = tmp_path / "application-secrets"
    secrets_dir.mkdir()
    values = {"CW_KEY_ID": "mounted-id", "CW_KEY_SECRET": "mounted-secret"}
    for name, content in secret_file_contents(values).items():
        (secrets_dir / name).write_text(content)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets_dir))
    for name in ("CW_KEY_ID", "CW_KEY_SECRET", "AWS_SHARED_CREDENTIALS_FILE"):
        monkeypatch.delenv(name, raising=False)

    assert polars_s3_storage_options("s3://marin-cw/data/run.parquet") == {
        "aws_access_key_id": "mounted-id",
        "aws_secret_access_key": "mounted-secret",
    }


def test_polars_options_defer_to_the_ambient_chain_without_credentials(config, monkeypatch):
    for name in (
        "CW_KEY_ID",
        "CW_KEY_SECRET",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SHARED_CREDENTIALS_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", "/no-such-iris-secrets-dir")

    assert polars_s3_storage_options("s3://marin-cw/data/run.parquet") == {}


def test_gcs_is_not_an_s3_backend(config):
    """GCS uses application default credentials, so asking for its S3 settings is an error."""
    with pytest.raises(ValueError, match="stores"):
        cluster_config.store_config(StoreType.GCS)


def test_refreshable_credential_process_rotates_live_s3fs_botocore_and_polars(config, tmp_path, monkeypatch):
    """Rotating credentials returned by credential_process refreshes an already-open s3fs handle,
    botocore client, and subsequent Polars storage options without restarting the process.
    """
    auth_headers: list[str] = []

    class _StubS3Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            auth_headers.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.send_header("ETag", '"stub"')
            self.send_header("Content-Length", "2")
            self.end_headers()

        def do_GET(self) -> None:
            auth_headers.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.send_header("ETag", '"stub"')
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _StubS3Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        secrets_dir = tmp_path / "secrets"
        secrets_dir.mkdir()
        creds_json = tmp_path / "active-creds.json"
        # Expire within botocore's 10m mandatory refresh window so the next request
        # after rotation immediately re-invokes credential_process without sleeping.
        soon = (datetime.now(UTC) + timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        creds_json.write_text(
            json.dumps(
                {
                    "Version": 1,
                    "AccessKeyId": "AKIA_ROTATE_V1",
                    "SecretAccessKey": "SECRET_ROTATE_V1",
                    "Expiration": soon,
                }
            )
        )
        helper = secrets_dir / "helper.py"
        helper.write_text(f"from pathlib import Path\nprint(Path({str(creds_json)!r}).read_text())\n")
        aws_creds = secrets_dir / AWS_CREDENTIALS_FILENAME
        aws_creds.write_text(f"[default]\ncredential_process = {sys.executable} {helper}\n")

        for name in (
            "CW_KEY_ID",
            "CW_KEY_SECRET",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_CONFIG_FILE",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets_dir))
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(aws_creds))
        monkeypatch.setenv("AWS_PROFILE", "default")
        monkeypatch.setenv("CW_S3_ENDPOINT", f"http://127.0.0.1:{port}")
        s3fs.S3FileSystem.clear_instance_cache()

        fs, path = filesystem_for("s3://marin-cw/data/shard.bin")
        boto_client = botocore.session.get_session().create_client(
            "s3",
            endpoint_url=f"http://127.0.0.1:{port}",
            region_name="US-EAST-02A",
        )
        assert fs.cat_file(path) == b"ok"
        assert "Credential=AKIA_ROTATE_V1/" in auth_headers[-1]
        boto_client.head_object(Bucket="marin-cw", Key="data/shard.bin")
        assert "Credential=AKIA_ROTATE_V1/" in auth_headers[-1]
        assert polars_s3_storage_options("s3://marin-cw/data/shard.parquet")["aws_access_key_id"] == "AKIA_ROTATE_V1"

        # Rotate the credential served by credential_process.
        later = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        tmp_target = creds_json.with_suffix(".tmp")
        tmp_target.write_text(
            json.dumps(
                {
                    "Version": 1,
                    "AccessKeyId": "AKIA_ROTATE_V2",
                    "SecretAccessKey": "SECRET_ROTATE_V2",
                    "Expiration": later,
                }
            )
        )
        os.replace(tmp_target, creds_json)

        # The SAME live s3fs handle and botocore client must pick up V2.
        assert fs.cat_file(path) == b"ok"
        assert "Credential=AKIA_ROTATE_V2/" in auth_headers[-1]
        boto_client.head_object(Bucket="marin-cw", Key="data/shard.bin")
        assert "Credential=AKIA_ROTATE_V2/" in auth_headers[-1]
        assert polars_s3_storage_options("s3://marin-cw/data/shard.parquet")["aws_access_key_id"] == "AKIA_ROTATE_V2"
    finally:
        server.shutdown()
        s3fs.S3FileSystem.clear_instance_cache()


def test_s3_credentials_resolves_aws_config_credential_process(config, tmp_path, monkeypatch):
    """Local CLI workflows using AWS_CONFIG_FILE credential_process resolve through s3_credentials."""
    helper = tmp_path / "mint.py"
    exp = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = json.dumps({"Version": 1, "AccessKeyId": "AKIA_CLI", "SecretAccessKey": "SEC_CLI", "Expiration": exp})
    helper.write_text(f"print({payload!r})\n")
    aws_config = tmp_path / "aws-config"
    aws_config.write_text(f"[default]\ncredential_process = {sys.executable} {helper}\n")

    for name in (
        "CW_KEY_ID",
        "CW_KEY_SECRET",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SHARED_CREDENTIALS_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path / "absent"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(aws_config))
    monkeypatch.setenv("AWS_PROFILE", "default")

    assert s3_credentials(StoreType.COREWEAVE) == ("AKIA_CLI", "SEC_CLI")


def test_configure_coreweave_s3_does_not_pin_credential_process_keys(config, tmp_path, monkeypatch):
    """configure_coreweave_s3 omits literal key/secret from fsspec.config.conf when
    credentials come from a credential_process profile so s3fs handles rotate past V1."""
    auth_headers: list[str] = []

    class _RecordingS3Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            auth_headers.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()

        def do_GET(self):
            auth_headers.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _RecordingS3Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    saved_conf = dict(fsspec.config.conf)
    try:
        creds_json = tmp_path / "creds.json"
        soon = (datetime.now(UTC) + timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        creds_json.write_text(
            json.dumps(
                {
                    "Version": 1,
                    "AccessKeyId": "AKIA_CONF_V1",
                    "SecretAccessKey": "SECRET_CONF_V1",
                    "Expiration": soon,
                }
            )
        )
        helper = tmp_path / "helper.py"
        helper.write_text(f"from pathlib import Path\nprint(Path({str(creds_json)!r}).read_text())\n")
        aws_creds = tmp_path / AWS_CREDENTIALS_FILENAME
        aws_creds.write_text(f"[default]\ncredential_process = {sys.executable} {helper}\n")

        for name in (
            "CW_KEY_ID",
            "CW_KEY_SECRET",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_CONFIG_FILE",
            "FSSPEC_S3",
            "AWS_ENDPOINT_URL",
            "AWS_REGION",
            "AWS_DEFAULT_REGION",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path / "absent"))
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(aws_creds))
        monkeypatch.setenv("AWS_PROFILE", "default")
        monkeypatch.setenv("CW_S3_ENDPOINT", f"http://127.0.0.1:{port}")
        fsspec.config.conf.clear()

        configure_coreweave_s3()
        assert "key" not in (fsspec.config.conf.get("s3") or {})
        assert "secret" not in (fsspec.config.conf.get("s3") or {})

        fs = s3fs.S3FileSystem()
        assert fs.cat_file("marin-cw/data/shard.bin") == b"ok"
        assert "Credential=AKIA_CONF_V1/" in auth_headers[-1]

        later = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        tmp_target = creds_json.with_suffix(".tmp")
        tmp_target.write_text(
            json.dumps(
                {
                    "Version": 1,
                    "AccessKeyId": "AKIA_CONF_V2",
                    "SecretAccessKey": "SECRET_CONF_V2",
                    "Expiration": later,
                }
            )
        )
        os.replace(tmp_target, creds_json)

        assert fs.cat_file("marin-cw/data/shard.bin") == b"ok"
        assert "Credential=AKIA_CONF_V2/" in auth_headers[-1]
    finally:
        server.shutdown()
        fsspec.config.conf.clear()
        fsspec.config.conf.update(saved_conf)
        s3fs.S3FileSystem.clear_instance_cache()


@pytest.fixture(params=["temporary", "mounted"])
def rotating_s3(request, tmp_path, monkeypatch):
    credentials = tmp_path / AWS_CREDENTIALS_FILENAME
    expiration = (datetime.now(UTC) + timedelta(hours=2)).isoformat()

    def rotate(key):
        if request.param == "temporary":
            write_aws_credentials_file(TemporaryS3Credentials(key, "test-secret", expiration), credentials)
        else:
            values = {"CW_KEY_ID": key, "CW_KEY_SECRET": "test-secret"}
            for name, value in secret_file_contents(values, directory=tmp_path).items():
                (tmp_path / name).write_text(value)

    rotate("old")
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials))
    monkeypatch.setenv("AWS_PROFILE", "default")
    monkeypatch.setitem(fsspec.config.conf, "s3", {})
    monkeypatch.setattr(s3_refresh, "_BACKOFF", ExponentialBackoff(initial=0.001, maximum=0.001, jitter=0))
    writes = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_PUT(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            key = self.headers["Authorization"].split("Credential=")[1].split("/")[0]
            writes.append((key, body, self.headers.get("If-Match"), self.headers.get("If-None-Match")))
            if self.path.endswith("/denied"):
                status, code = 403, "AccessDenied"
            elif key == "old" or self.path.endswith("/persistent"):
                rotate("new")
                status, code = 403, "ExpiredToken" if self.path.endswith("/update") else "InvalidAccessKeyId"
            elif self.path.endswith("/conflict"):
                status, code = 412, "PreconditionFailed"
            else:
                status, code = 200, None
            response = f"<Error><Code>{code}</Code></Error>".encode() if code else b""
            self.send_response(status)
            self.send_header("ETag", '"v2"')
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def do_GET(self):
            listing = (
                b"<ListBucketResult><Name>test_bucket</Name><Prefix></Prefix><KeyCount>1</KeyCount>"
                b"<EncodingType>url</EncodingType><IsTruncated>false</IsTruncated>"
                b"<Contents><Key>a%2520b</Key><Size>1</Size></Contents></ListBucketResult>"
            )
            self.send_response(200)
            self.send_header("Content-Length", str(len(listing)))
            self.end_headers()
            self.wfile.write(listing)

        def do_HEAD(self):
            key = self.headers["Authorization"].split("Credential=")[1].split("/")[0]
            writes.append((key, None, None, None))
            if key == "old" or self.path.endswith("/denied"):
                rotate("new")
                status = 403
            else:
                status = 200
            self.send_response(status)
            self.send_header("ETag", '"v2"')
            self.send_header("Content-Length", "0")
            self.end_headers()

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        endpoint = f"http://127.0.0.1:{server.server_port}"
        try:
            yield endpoint, writes
        finally:
            server.shutdown()
            S3ConditionalObject._client.cache_clear()


def test_s3fs_replays_trace_and_keeps_rotated_key(rotating_s3):
    endpoint, writes = rotating_s3
    fs = filesystem("s3", endpoint_url=endpoint, skip_instance_cache=True)
    for payload in (b"trace", b"result"):
        with fs.open("test_bucket/trace", "wb") as stream:
            stream.write(payload)
    assert writes == [("old", b"trace", None, None), ("new", b"trace", None, None), ("new", b"result", None, None)]


def test_s3fs_reloads_profile_from_fsspec_config(rotating_s3, monkeypatch):
    endpoint, writes = rotating_s3
    monkeypatch.setenv("AWS_PROFILE", "missing")
    monkeypatch.setitem(fsspec.config.conf, "s3", {"profile": "default"})
    fs = filesystem("s3", endpoint_url=endpoint, skip_instance_cache=True)
    fs.pipe_file("test_bucket/trace", b"trace")
    assert [key for key, *_ in writes] == ["old", "new"]


def test_s3fs_retries_rejected_head_with_rotated_key(rotating_s3):
    endpoint, writes = rotating_s3
    fs = filesystem("s3", endpoint_url=endpoint, skip_instance_cache=True)
    assert fs.info("test_bucket/trace")["ETag"] == '"v2"'
    assert writes == [("old", None, None, None), ("new", None, None, None)]


def test_s3fs_denied_head_propagates_after_reloads(rotating_s3):
    endpoint, writes = rotating_s3
    fs = filesystem("s3", endpoint_url=endpoint, skip_instance_cache=True)
    with pytest.raises(PermissionError):
        fs.info("test_bucket/denied")
    assert [key for key, *_ in writes] == ["old", "new"]


def test_s3fs_session_refresh_decodes_listed_keys_once(rotating_s3):
    endpoint, _ = rotating_s3
    fs = filesystem("s3", endpoint_url=endpoint, skip_instance_cache=True)
    for refresh in (False, True):
        fs.connect(refresh=refresh)
        assert fs.ls("test_bucket", refresh=True) == ["test_bucket/a%20b"]


def test_s3_replays_conditional_update_after_expired_token(rotating_s3):
    endpoint, writes = rotating_s3
    obj = S3ConditionalObject("s3://test_bucket/update", endpoint)
    assert obj.write(b"update", expected_version='"v1"') == '"v2"'
    assert writes == [("old", b"update", '"v1"', None), ("new", b"update", '"v1"', None)]


def test_s3_replayed_create_propagates_conflict(rotating_s3):
    endpoint, writes = rotating_s3
    obj = S3ConditionalObject("s3://test_bucket/conflict", endpoint)
    with pytest.raises(ConditionalWriteError):
        obj.write(b"create", expected_version=None)
    assert writes == [("old", b"create", None, "*"), ("new", b"create", None, "*")]


@pytest.mark.parametrize(
    ("path", "code", "attempts"), [("denied", "AccessDenied", 1), ("persistent", "InvalidAccessKeyId", 3)]
)
def test_s3_persistent_auth_failure_propagates(rotating_s3, path, code, attempts):
    endpoint, writes = rotating_s3
    obj = S3ConditionalObject(prefix_join("s3://test_bucket", path), endpoint)
    with pytest.raises(ClientError) as error:
        obj.write(b"fail", expected_version=None)
    assert error.value.response["Error"]["Code"] == code
    assert len(writes) == attempts
