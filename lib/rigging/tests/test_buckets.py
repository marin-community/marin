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
from fsspec.implementations.local import LocalFileSystem
from rigging.filesystem.buckets import MissingCredentials, filesystem_for
from rigging.filesystem.cluster_config import StoreType, load_cluster_config, use_data_config
from rigging.filesystem.s3_compat import (
    configure_coreweave_s3,
    polars_s3_storage_options,
    s3_credential_options,
    s3_credentials,
)
from rigging.secrets import AWS_CREDENTIALS_FILENAME, secret_file_contents, secret_file_environment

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
    values = {"CW_KEY_ID": "storage-id", "CW_KEY_SECRET": "storage-secret", "CW_SESSION_TOKEN": "storage-session"}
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
    assert (native.access_key, native.secret_key, native.token) == ("storage-id", "storage-secret", "storage-session")


def test_shared_profile_session_token_reaches_polars_and_s3fs(config, tmp_path, monkeypatch):
    profile = tmp_path / "credentials"
    profile.write_text(
        "[default]\naws_access_key_id = id\naws_secret_access_key = secret\naws_session_token = session\n"
    )
    monkeypatch.delenv("CW_KEY_ID")
    monkeypatch.delenv("CW_KEY_SECRET")
    monkeypatch.setenv("AWS_PROFILE", "default")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(profile))
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    url = "s3://marin-cw/data/run.parquet"
    assert polars_s3_storage_options(url) == {
        "aws_access_key_id": "id",
        "aws_secret_access_key": "secret",
        "aws_session_token": "session",
    }
    filesystem, _ = filesystem_for(url)
    assert filesystem.token == "session"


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


def test_generic_s3_options_keep_the_generic_aws_pair(config, monkeypatch):
    """A generic s3:// client must not be signed with a CoreWeave pair that is also present."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "generic-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "generic-secret")
    assert s3_credential_options() == {"key": "generic-key", "secret": "generic-secret"}
    assert filesystem_for("s3://marin-cw/x")[0].key == "cw-key"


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
        # The launch key also arrives as file-mounted AWS secrets. They are a stale
        # copy of the key the profile renews and must not be copied into clients.
        (secrets_dir / "CW_KEY_ID").write_text("launch-key")
        (secrets_dir / "CW_KEY_SECRET").write_text("launch-secret")
        (secrets_dir / "AWS_ACCESS_KEY_ID").write_text("launch-key")
        (secrets_dir / "AWS_SECRET_ACCESS_KEY").write_text("launch-secret")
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
        configure_coreweave_s3()
        assert s3_credential_options() == {}

        fs, path = filesystem_for("s3://marin-cw/data/shard.bin")
        runs = tmp_path / "helper-runs"
        helper.write_text(
            "from pathlib import Path\n"
            f"with Path({str(runs)!r}).open('a') as log:\n"
            "    log.write('run\\n')\n"
            f"print(Path({str(creds_json)!r}).read_text())\n"
        )
        boto_client = botocore.session.get_session().create_client(
            "s3",
            endpoint_url=f"http://127.0.0.1:{port}",
            region_name="US-EAST-02A",
        )
        assert fs.cat_file(path) == b"ok"
        assert "Credential=AKIA_ROTATE_V1/" in auth_headers[-1]
        boto_client.head_object(Bucket="marin-cw", Key="data/shard.bin")
        assert "Credential=AKIA_ROTATE_V1/" in auth_headers[-1]
        assert s3_credentials(StoreType.COREWEAVE) == ("AKIA_ROTATE_V1", "SECRET_ROTATE_V1")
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
                    "SessionToken": "SESSION_V2",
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
        # The first scan must refresh V1. Later scans must reuse V2.
        runs.write_text("")
        for shard in range(50):
            assert polars_s3_storage_options(f"s3://marin-cw/data/{shard}.parquet") == {
                "aws_access_key_id": "AKIA_ROTATE_V2",
                "aws_secret_access_key": "SECRET_ROTATE_V2",
                "aws_session_token": "SESSION_V2",
            }
        assert len(runs.read_text().splitlines()) == 1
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
