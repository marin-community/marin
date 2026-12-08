# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for bucket-routed filesystems: which backend a URL resolves to, and the
endpoint and credentials it is built with."""

import json
import os
from datetime import UTC, datetime, timedelta

import botocore.session
import fsspec
import pytest
import rigging.filesystem.cluster_config as cluster_config
import s3fs
from aiobotocore.credentials import AioRefreshableCredentials
from fsspec.asyn import sync
from fsspec.implementations.local import LocalFileSystem
from rigging.cw_oidc import TemporaryS3Credentials, write_aws_credentials_file
from rigging.filesystem.buckets import MissingCredentials, filesystem_for
from rigging.filesystem.cluster_config import StoreType, load_cluster_config, use_data_config
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import (
    configure_coreweave_s3,
    polars_s3_storage_options,
    s3_credentials,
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
    for name in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "CW_S3_ENDPOINT",
        "R2_S3_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)
    with use_data_config(load_cluster_config("test")):
        yield
    s3fs.S3FileSystem.clear_instance_cache()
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


def _clear_static_cw_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    for name in (
        "CW_KEY_ID",
        "CW_KEY_SECRET",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_ENDPOINT_URL",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "FSSPEC_S3",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path / "empty-secrets"))
    monkeypatch.setitem(fsspec.config.conf, "s3", {})
    s3fs.S3FileSystem.clear_instance_cache()


def _close_s3_session(fs: s3fs.S3FileSystem) -> None:
    if getattr(fs, "_s3creator", None) is not None:
        sync(fs.loop, fs._s3creator.__aexit__, None, None, None)


def test_credential_process_authenticates_bucket_routing_and_rotates(config, tmp_path, monkeypatch):
    """A ``marin-cw-creds`` ``credential_process``-only ``.aws-credentials`` file authenticates
    ``s3_credentials()``, ``polars_s3_storage_options()``, and ``filesystem_for()``, preserves
    ``SessionToken``, and picks up rotated credentials on the same cached filesystem instance.
    """
    _clear_static_cw_env(monkeypatch, tmp_path)
    creds_file = tmp_path / "cw-creds" / ".aws-credentials"
    exp_v1 = (datetime.now(UTC) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_aws_credentials_file(
        TemporaryS3Credentials("CW_PROC_V1", "secret-v1", exp_v1, "token-v1"),
        creds_file,
    )
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds_file))
    monkeypatch.setenv("CW_S3_ENDPOINT", "https://cwobject.com")

    # Even if an unrelated AWS_CONFIG_FILE defines a conflicting default profile or
    # fsspec.config.conf["s3"] has stale static keys, bucket routing uses the process profile.
    conflicting_config = tmp_path / "aws-config"
    conflicting_config.write_text(
        "[default]\nsso_start_url = https://wrong.example\nsso_region = us-east-1\n"
        "aws_access_key_id = WRONG\naws_secret_access_key = WRONG\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(conflicting_config))
    monkeypatch.setitem(fsspec.config.conf, "s3", {"key": "stale-key", "secret": "stale-secret"})

    assert s3_credentials(StoreType.COREWEAVE) == ("CW_PROC_V1", "secret-v1")
    assert polars_s3_storage_options("s3://marin-cw/data/run.parquet") == {
        "aws_access_key_id": "CW_PROC_V1",
        "aws_secret_access_key": "secret-v1",
        "aws_session_token": "token-v1",
    }

    cw_fs, cw_path = filesystem_for("s3://marin-cw/data/x.json")
    cw_fs_again, _ = filesystem_for("s3://marin-cw/data/y.json")
    assert cw_fs is cw_fs_again
    assert cw_path == "marin-cw/data/x.json"
    assert (cw_fs.key, cw_fs.secret, cw_fs.token) == (None, None, None)
    assert cw_fs.endpoint_url == "https://cwobject.com"
    assert cw_fs.client_kwargs["region_name"] == "US-EAST-02A"
    assert cw_fs.config_kwargs["s3"] == {"addressing_style": "virtual"}

    # R2 still routes with its own explicit keys alongside CoreWeave's credential_process.
    r2_fs, _ = filesystem_for("s3://marin-na/data/x.json")
    assert (r2_fs.key, r2_fs.secret, r2_fs.token) == ("r2-key", "r2-secret", None)

    try:
        cw_fs.connect()
        provider_creds = cw_fs._s3._request_signer._credentials
        assert isinstance(provider_creds, AioRefreshableCredentials)
        frozen_v1 = sync(cw_fs.loop, provider_creds.get_frozen_credentials)
        assert (frozen_v1.access_key, frozen_v1.secret_key, frozen_v1.token) == (
            "CW_PROC_V1",
            "secret-v1",
            "token-v1",
        )

        # Simulate sidecar rotation writing fresh credentials and entering the refresh window.
        exp_v2 = (datetime.now(UTC) + timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        write_aws_credentials_file(
            TemporaryS3Credentials("CW_PROC_V2", "secret-v2", exp_v2, "token-v2"),
            creds_file,
        )
        assert s3_credentials(StoreType.COREWEAVE) == ("CW_PROC_V2", "secret-v2")
        assert polars_s3_storage_options("s3://marin-cw/data/run.parquet") == {
            "aws_access_key_id": "CW_PROC_V2",
            "aws_secret_access_key": "secret-v2",
            "aws_session_token": "token-v2",
        }

        provider_creds._expiry_time = datetime.now(UTC) + timedelta(minutes=5)
        frozen_v2 = sync(cw_fs.loop, provider_creds.get_frozen_credentials)
        assert (frozen_v2.access_key, frozen_v2.secret_key, frozen_v2.token) == (
            "CW_PROC_V2",
            "secret-v2",
            "token-v2",
        )
    finally:
        _close_s3_session(cw_fs)


def test_configure_coreweave_s3_with_credential_process_sets_virtual_host_and_rotates(config, tmp_path, monkeypatch):
    """``configure_coreweave_s3()`` must configure ``FSSPEC_S3`` (including virtual-host
    addressing on ``cwobject.com``) without freezing static keys when credentials come from
    a ``credential_process`` profile.
    """
    _clear_static_cw_env(monkeypatch, tmp_path)
    creds_file = tmp_path / "cw-creds" / ".aws-credentials"
    exp_v1 = (datetime.now(UTC) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_aws_credentials_file(
        TemporaryS3Credentials("CW_CFG_V1", "cfg-secret-v1", exp_v1, "cfg-token-v1"),
        creds_file,
    )
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds_file))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "nonexistent-aws-config"))
    monkeypatch.setenv("CW_S3_ENDPOINT", "https://cwobject.com")

    configure_coreweave_s3()

    fsspec_s3 = json.loads(os.environ["FSSPEC_S3"])
    assert fsspec_s3["endpoint_url"] == "https://cwobject.com"
    assert fsspec_s3["config_kwargs"]["s3"] == {"addressing_style": "virtual"}
    assert "key" not in (fsspec.config.conf.get("s3") or {})
    assert "secret" not in (fsspec.config.conf.get("s3") or {})
    assert "token" not in (fsspec.config.conf.get("s3") or {})

    fs, path = url_to_fs("s3://marin-cw/data/item.json")
    assert path == "marin-cw/data/item.json"
    assert (fs.key, fs.secret, fs.token) == (None, None, None)
    assert fs.endpoint_url == "https://cwobject.com"
    assert fs.config_kwargs["s3"] == {"addressing_style": "virtual"}

    try:
        fs.connect()
        provider_creds = fs._s3._request_signer._credentials
        assert isinstance(provider_creds, AioRefreshableCredentials)
        frozen_v1 = sync(fs.loop, provider_creds.get_frozen_credentials)
        assert (frozen_v1.access_key, frozen_v1.secret_key, frozen_v1.token) == (
            "CW_CFG_V1",
            "cfg-secret-v1",
            "cfg-token-v1",
        )

        exp_v2 = (datetime.now(UTC) + timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        write_aws_credentials_file(
            TemporaryS3Credentials("CW_CFG_V2", "cfg-secret-v2", exp_v2, "cfg-token-v2"),
            creds_file,
        )
        provider_creds._expiry_time = datetime.now(UTC) + timedelta(minutes=5)
        frozen_v2 = sync(fs.loop, provider_creds.get_frozen_credentials)
        assert (frozen_v2.access_key, frozen_v2.secret_key, frozen_v2.token) == (
            "CW_CFG_V2",
            "cfg-secret-v2",
            "cfg-token-v2",
        )
    finally:
        _close_s3_session(fs)


def test_credential_process_respects_aws_profile_and_missing_or_empty_profiles(config, tmp_path, monkeypatch):
    _clear_static_cw_env(monkeypatch, tmp_path)
    creds_file = tmp_path / "cw-creds" / ".aws-credentials"
    exp = (datetime.now(UTC) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_aws_credentials_file(
        TemporaryS3Credentials("CW_NAMED_KEY", "named-secret", exp),
        creds_file,
        profile="cw-marina",
    )
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds_file))

    # Default profile is absent in the file: fail closed and no-op configure_coreweave_s3.
    assert s3_credentials(StoreType.COREWEAVE) is None
    configure_coreweave_s3()
    assert "FSSPEC_S3" not in os.environ
    with pytest.raises(MissingCredentials, match="CW_KEY_ID"):
        filesystem_for("s3://marin-cw/data")

    # Selecting the matching profile resolves credentials (without SessionToken when absent).
    monkeypatch.setenv("AWS_PROFILE", "cw-marina")
    assert s3_credentials(StoreType.COREWEAVE) == ("CW_NAMED_KEY", "named-secret")
    assert polars_s3_storage_options("s3://marin-cw/data/run.parquet") == {
        "aws_access_key_id": "CW_NAMED_KEY",
        "aws_secret_access_key": "named-secret",
    }
    fs, _ = filesystem_for("s3://marin-cw/data")
    try:
        fs.connect()
        frozen = sync(fs.loop, fs._s3._request_signer._credentials.get_frozen_credentials)
        assert (frozen.access_key, frozen.secret_key, frozen.token) == ("CW_NAMED_KEY", "named-secret", None)
    finally:
        _close_s3_session(fs)

    # Nonexistent credentials file or empty credential_process fails closed.
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "does-not-exist"))
    assert s3_credentials(StoreType.COREWEAVE) is None

    empty_file = tmp_path / "empty-process"
    empty_file.write_text("[cw-marina]\ncredential_process =   \n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(empty_file))
    assert s3_credentials(StoreType.COREWEAVE) is None
    with pytest.raises(MissingCredentials, match="CW_KEY_ID"):
        filesystem_for("s3://marin-cw/data")


def test_explicit_env_credentials_preserve_matching_session_token_without_leaking_across_stores(
    config, tmp_path, monkeypatch
):
    """Matches ``marin-cw-creds --format env`` exports: CoreWeave picks up ``AWS_SESSION_TOKEN``
    when ``AWS_ACCESS_KEY_ID``/``AWS_SECRET_ACCESS_KEY`` match ``CW_KEY_ID``/``CW_KEY_SECRET``,
    while R2's distinct keys do not inherit CoreWeave's session token.
    """
    _clear_static_cw_env(monkeypatch, tmp_path)
    monkeypatch.setenv("CW_KEY_ID", "cw-temp-id")
    monkeypatch.setenv("CW_KEY_SECRET", "cw-temp-secret")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "cw-temp-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "cw-temp-secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "cw-temp-token")

    cw_fs, _ = filesystem_for("s3://marin-cw/data")
    r2_fs, _ = filesystem_for("s3://marin-na/data")
    assert (cw_fs.key, cw_fs.secret, cw_fs.token) == ("cw-temp-id", "cw-temp-secret", "cw-temp-token")
    assert (r2_fs.key, r2_fs.secret, r2_fs.token) == ("r2-key", "r2-secret", None)
    assert polars_s3_storage_options("s3://marin-cw/data/run.parquet") == {
        "aws_access_key_id": "cw-temp-id",
        "aws_secret_access_key": "cw-temp-secret",
        "aws_session_token": "cw-temp-token",
    }
    assert polars_s3_storage_options("s3://marin-na/data/run.parquet") == {
        "aws_access_key_id": "r2-key",
        "aws_secret_access_key": "r2-secret",
    }

    configure_coreweave_s3()
    assert fsspec.config.conf["s3"]["token"] == "cw-temp-token"


def test_static_shared_credentials_file_preserves_session_token(config, tmp_path, monkeypatch):
    _clear_static_cw_env(monkeypatch, tmp_path)
    creds_file = tmp_path / ".aws-credentials"
    creds_file.write_text(
        "[default]\n"
        "aws_access_key_id = static-id\n"
        "aws_secret_access_key = static-secret\n"
        "aws_session_token = static-token\n"
    )
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds_file))

    cw_fs, _ = filesystem_for("s3://marin-cw/data")
    assert (cw_fs.key, cw_fs.secret, cw_fs.token) == ("static-id", "static-secret", "static-token")
    assert polars_s3_storage_options("s3://marin-cw/data/run.parquet") == {
        "aws_access_key_id": "static-id",
        "aws_secret_access_key": "static-secret",
        "aws_session_token": "static-token",
    }
    configure_coreweave_s3()
    assert fsspec.config.conf["s3"]["key"] == "static-id"
    assert fsspec.config.conf["s3"]["secret"] == "static-secret"
    assert fsspec.config.conf["s3"]["token"] == "static-token"


def test_explicit_cw_env_takes_precedence_over_credential_process(config, tmp_path, monkeypatch):
    creds_file = tmp_path / "cw-creds" / ".aws-credentials"
    exp = (datetime.now(UTC) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_aws_credentials_file(
        TemporaryS3Credentials("CW_PROC_ID", "proc-secret", exp, "proc-token"),
        creds_file,
    )
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds_file))

    assert s3_credentials(StoreType.COREWEAVE) == ("cw-key", "cw-secret")
    cw_fs, _ = filesystem_for("s3://marin-cw/data")
    assert (cw_fs.key, cw_fs.secret, cw_fs.token) == ("cw-key", "cw-secret", None)
