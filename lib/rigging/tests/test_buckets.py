# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for bucket-routed filesystems: which backend a URL resolves to, and the
endpoint and credentials it is built with."""

import datetime as dt

import botocore.session
import fsspec
import pytest
import rigging.filesystem.cluster_config as cluster_config
import rigging.filesystem.s3_compat as s3_compat
import s3fs
from fsspec.implementations.local import LocalFileSystem
from rigging.cw_oidc import TemporaryS3Credentials
from rigging.filesystem.buckets import MissingCredentials, filesystem_for
from rigging.filesystem.cluster_config import StoreType, load_cluster_config, use_data_config
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import (
    configure_coreweave_s3,
    polars_s3_storage_options,
    reset_s3_credential_caches,
)
from rigging.secrets import secret_file_contents, secret_file_environment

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
    for name, value in secret_file_contents(values).items():
        (tmp_path / name).write_text(value)
    for name, value in secret_file_environment(values, directory=tmp_path).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("AWS_PROFILE", "default")
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path / "application-secrets"))
    for name in ("CW_KEY_ID", "CW_KEY_SECRET", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    filesystem, _ = filesystem_for("s3://marin-cw/data")
    native = botocore.session.get_session().get_credentials().get_frozen_credentials()
    assert (filesystem.key, filesystem.secret) == ("storage-id", "storage-secret")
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


def test_rotating_shared_credentials_file_refreshes_s3fs_without_stale_cache(config, tmp_path, monkeypatch):
    creds_file = tmp_path / "credentials"

    def write_creds(key: str, secret: str, token: str) -> None:
        tmp = tmp_path / "credentials.tmp"
        tmp.write_text(
            f"[default]\naws_access_key_id = {key}\naws_secret_access_key = {secret}\naws_session_token = {token}\n",
            encoding="utf-8",
        )
        tmp.replace(creds_file)

    for name in (
        "CW_KEY_ID",
        "CW_KEY_SECRET",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "CW_OIDC_ROLE",
        "FSSPEC_S3",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds_file))
    monkeypatch.setenv("AWS_PROFILE", "default")
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path / "empty-secrets"))
    fsspec.config.conf.pop("s3", None)
    s3fs.S3FileSystem.clear_instance_cache()
    reset_s3_credential_caches()

    write_creds("cw-key-v1", "cw-secret-v1", "cw-token-v1")
    configure_coreweave_s3()

    fs_v1, _ = filesystem_for("s3://marin-cw/data/a.parquet")
    assert filesystem_for("s3://marin-cw/data/a.parquet")[0] is fs_v1
    factory_fs_v1, _ = url_to_fs("s3://marin-cw/data/a.parquet")
    assert (fs_v1.key, fs_v1.secret, fs_v1.token) == ("cw-key-v1", "cw-secret-v1", "cw-token-v1")
    assert (factory_fs_v1.key, factory_fs_v1.secret, factory_fs_v1.token) == ("cw-key-v1", "cw-secret-v1", "cw-token-v1")
    assert polars_s3_storage_options("s3://marin-cw/data/a.parquet") == {
        "aws_access_key_id": "cw-key-v1",
        "aws_secret_access_key": "cw-secret-v1",
        "aws_session_token": "cw-token-v1",
    }

    # Sidecar atomically rotates credentials file; subsequent lookups pick up v2 and evict v1.
    write_creds("cw-key-v2", "cw-secret-v2", "cw-token-v2")
    fs_v2, _ = filesystem_for("s3://marin-cw/data/a.parquet")
    factory_fs_v2, _ = url_to_fs("s3://marin-cw/data/a.parquet")
    assert (fs_v2.key, fs_v2.secret, fs_v2.token) == ("cw-key-v2", "cw-secret-v2", "cw-token-v2")
    assert (factory_fs_v2.key, factory_fs_v2.secret, factory_fs_v2.token) == ("cw-key-v2", "cw-secret-v2", "cw-token-v2")
    assert polars_s3_storage_options("s3://marin-cw/data/a.parquet") == {
        "aws_access_key_id": "cw-key-v2",
        "aws_secret_access_key": "cw-secret-v2",
        "aws_session_token": "cw-token-v2",
    }

    # Rotating back to v1 constructs a fresh filesystem rather than reusing the evicted instance.
    write_creds("cw-key-v1", "cw-secret-v1", "cw-token-v1")
    assert filesystem_for("s3://marin-cw/data/a.parquet")[0] is not fs_v1


def test_cw_oidc_role_mints_and_refreshes_before_expiry(config, tmp_path, monkeypatch):
    for name in (
        "CW_KEY_ID",
        "CW_KEY_SECRET",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_SHARED_CREDENTIALS_FILE",
        "FSSPEC_S3",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CW_OIDC_ROLE", "cw-marina")
    monkeypatch.setenv("CW_OIDC_K8S_ROLE", "marina")
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path / "empty-secrets"))
    fsspec.config.conf.pop("s3", None)
    s3fs.S3FileSystem.clear_instance_cache()
    reset_s3_credential_caches()

    monotonic_clock = [1000.0]
    wall_clock = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)
    minted = iter(
        [
            TemporaryS3Credentials(
                access_key_id="oidc-v1",
                secret_access_key="oidc-secret-v1",
                expiration=(wall_clock + dt.timedelta(minutes=30)).isoformat(),
                session_token="oidc-tok-v1",
            ),
            TemporaryS3Credentials(
                access_key_id="oidc-v2",
                secret_access_key="oidc-secret-v2",
                expiration=(wall_clock + dt.timedelta(minutes=90)).isoformat(),
                session_token="oidc-tok-v2",
            ),
        ]
    )
    monkeypatch.setattr(s3_compat, "mint_cw_s3_via_openbao", lambda *_a, **_kw: next(minted))
    monkeypatch.setattr(s3_compat.time, "monotonic", lambda: monotonic_clock[0])
    monkeypatch.setattr(s3_compat.time, "time", lambda: wall_clock.timestamp())

    fs_v1, _ = filesystem_for("s3://marin-cw/x")
    assert (fs_v1.key, fs_v1.token) == ("oidc-v1", "oidc-tok-v1")
    # Still within lifetime: cached credentials are reused.
    monotonic_clock[0] += 600.0
    assert filesystem_for("s3://marin-cw/x")[0].key == "oidc-v1"

    # Past refresh margin (30m - 5m = 25m = 1500s): re-mints v2.
    monotonic_clock[0] += 1000.0
    fs_v2, _ = filesystem_for("s3://marin-cw/x")
    assert (fs_v2.key, fs_v2.token) == ("oidc-v2", "oidc-tok-v2")
