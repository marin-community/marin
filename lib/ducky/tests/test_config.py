# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
from ducky.config import DEFAULT_DATAKIT_ROOT, DuckyConfig

_BASE_ENV = {"DUCKY_SCRATCH_BUCKET": "/tmp/ducky"}
_GCS_ENV = {"DUCKY_GCS_HMAC_KEY_ID": "k", "DUCKY_GCS_HMAC_SECRET": "s"}


@pytest.fixture(autouse=True)
def _clear_ducky_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("DUCKY_"):
            monkeypatch.delenv(key, raising=False)


def _set(monkeypatch, env: dict[str, str]) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def test_requires_scratch_bucket(monkeypatch):
    with pytest.raises(ValueError, match="DUCKY_SCRATCH_BUCKET"):
        DuckyConfig.from_environment()


def test_no_backend_creds_is_allowed(monkeypatch):
    _set(monkeypatch, _BASE_ENV)
    config = DuckyConfig.from_environment()
    assert config.scratch_bucket == "/tmp/ducky"
    assert not config.gcs_enabled
    assert not config.r2_enabled
    assert not config.cw_enabled


def test_full_backend_enables_it(monkeypatch):
    _set(monkeypatch, {**_BASE_ENV, **_GCS_ENV})
    config = DuckyConfig.from_environment()
    assert config.gcs_enabled
    assert not config.r2_enabled


def test_partial_backend_creds_raise(monkeypatch):
    _set(monkeypatch, {**_BASE_ENV, "DUCKY_GCS_HMAC_KEY_ID": "k"})  # secret missing
    with pytest.raises(ValueError, match="partially configured"):
        DuckyConfig.from_environment()


def test_datakit_root_falls_back_without_marin_prefix(monkeypatch):
    monkeypatch.delenv("MARIN_PREFIX", raising=False)
    _set(monkeypatch, _BASE_ENV)
    assert DuckyConfig.from_environment().datakit_root == DEFAULT_DATAKIT_ROOT


def test_datakit_root_derived_from_marin_prefix(monkeypatch):
    _set(monkeypatch, {**_BASE_ENV, "MARIN_PREFIX": "gs://marin-eu-west4"})
    assert DuckyConfig.from_environment().datakit_root == "gs://marin-eu-west4/normalized"


def test_empty_datakit_root_disables_catalog(monkeypatch):
    # an explicit empty DUCKY_DATAKIT_ROOT wins over MARIN_PREFIX and disables the views
    _set(monkeypatch, {**_BASE_ENV, "MARIN_PREFIX": "gs://marin-eu-west4", "DUCKY_DATAKIT_ROOT": ""})
    assert DuckyConfig.from_environment().datakit_root is None


def test_directly_constructed_config_has_no_catalog_roots():
    # Unit tests build DuckyConfig directly; roots must default to None so a runner doesn't
    # reach the network binding views.
    assert DuckyConfig(scratch_bucket="/tmp/ducky").datakit_root is None


def test_effective_allowlist_includes_configured_roots():
    config = DuckyConfig(
        scratch_bucket="/tmp/ducky",
        allowed_buckets=("gs://marin-us-east5",),
        datakit_root="gs://marin-eu-west4/normalized",
    )
    eff = config.effective_allowed_buckets
    assert "gs://marin-us-east5" in eff
    assert "gs://marin-eu-west4/normalized" in eff  # cross-region datakit root is readable


def test_effective_allowlist_empty_stays_allow_all():
    # an empty allowlist means allow-all; adding roots must not turn it into a restrictive list
    config = DuckyConfig(scratch_bucket="/tmp/ducky", allowed_buckets=(), datakit_root="gs://x/normalized")
    assert config.effective_allowed_buckets == ()


def test_allowed_buckets_parsed_from_env(monkeypatch):
    _set(monkeypatch, {**_BASE_ENV, "DUCKY_ALLOWED_BUCKETS": "gs://marin-,s3://marin-"})
    config = DuckyConfig.from_environment()
    assert config.allowed_buckets == ("gs://marin-", "s3://marin-")


def test_persist_cache_defaults_on_and_parses_falsey(monkeypatch):
    _set(monkeypatch, _BASE_ENV)
    assert DuckyConfig.from_environment().persist_cache is True
    for falsey in ("0", "false", "no", "off", ""):
        _set(monkeypatch, {"DUCKY_PERSIST_CACHE": falsey})
        assert DuckyConfig.from_environment().persist_cache is False
    _set(monkeypatch, {"DUCKY_PERSIST_CACHE": "1"})
    assert DuckyConfig.from_environment().persist_cache is True


def test_catalog_root_prefixes_are_exempt_roots():
    # the configured catalog root is surfaced for cross-region exemption
    config = DuckyConfig(
        scratch_bucket="/tmp/ducky",
        allowed_buckets=("gs://marin-",),
        datakit_root="gs://marin-eu-west4/normalized",
    )
    assert config.catalog_root_prefixes == ("gs://marin-eu-west4/normalized",)
    # a None root is dropped
    assert DuckyConfig(scratch_bucket="/tmp/ducky").catalog_root_prefixes == ()
