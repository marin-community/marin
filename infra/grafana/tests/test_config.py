# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from config import BridgeConfig, CloudflareAccessCredentials, Ed25519FinelogAuth, StaticFinelogAuth

LOOM_ENV = (
    "LOOM_ALERT_URL",
    "LOOM_ALERT_PROFILE",
    "LOOM_ALERT_REPOSITORY",
)

HUB_ENV = (
    "MARIN_FINELOG_URL",
    "MARIN_IRIS_URL",
    "MARIN_DEV_FINELOG_URL",
    "MARIN_DEV_IRIS_URL",
    "CF_ACCESS_CLIENT_ID",
    "CF_ACCESS_CLIENT_SECRET",
    "FINELOG_BEARER_TOKEN",
    "FINELOG_SIGNING_KEY",
    "FINELOG_SIGNING_ISSUER",
)


def test_loom_alert_configuration_is_explicit(monkeypatch):
    for name in LOOM_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOOM_ALERT_URL", "https://loom.example.com/")
    monkeypatch.setenv("LOOM_ALERT_PROFILE", "ops")
    monkeypatch.setenv("LOOM_ALERT_REPOSITORY", "marin-community/marin")
    monkeypatch.setenv("SLACK_ALERTS_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_ALERTS_CHANNEL", "C0123ABCD")

    config = BridgeConfig.from_environment()

    assert config.loom_alerts is not None
    assert config.loom_alerts.url == "https://loom.example.com"
    assert config.loom_alerts.profile == "ops"
    assert config.loom_alerts.repository == "marin-community/marin"
    assert config.loom_alerts.slack.bot_token == "xoxb-test"
    assert config.loom_alerts.slack.channel == "C0123ABCD"


def test_partial_loom_alert_configuration_fails_fast(monkeypatch):
    for name in LOOM_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOOM_ALERT_URL", "https://loom.example.com")

    with pytest.raises(ValueError, match="LOOM_ALERT_PROFILE"):
        BridgeConfig.from_environment()


def test_alert_delivery_without_a_slack_destination_fails_fast(monkeypatch):
    """The bridge is the only thing that announces critical alerts now that
    Grafana's Slack receiver is gone, so a missing token must not boot."""
    for name in LOOM_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOOM_ALERT_URL", "https://loom.example.com")
    monkeypatch.setenv("LOOM_ALERT_PROFILE", "ops")
    monkeypatch.setenv("LOOM_ALERT_REPOSITORY", "marin-community/marin")

    with pytest.raises(ValueError, match="SLACK_ALERTS_BOT_TOKEN"):
        BridgeConfig.from_environment()


def test_a_secret_payload_with_a_trailing_newline_is_usable(monkeypatch):
    """Secret Manager serves whatever bytes it was given, and a payload created
    from a shell pipeline usually ends in a newline. Unstripped, the token reaches
    an Authorization header and the channel reaches a request body."""
    for name in LOOM_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOOM_ALERT_URL", "https://loom.example.com")
    monkeypatch.setenv("LOOM_ALERT_PROFILE", "ops")
    monkeypatch.setenv("LOOM_ALERT_REPOSITORY", "marin-community/marin")
    monkeypatch.setenv("SLACK_ALERTS_BOT_TOKEN", "xoxb-test\n")
    monkeypatch.setenv("SLACK_ALERTS_CHANNEL", "C0123ABCD\n")

    config = BridgeConfig.from_environment()

    assert config.loom_alerts is not None
    assert config.loom_alerts.slack.bot_token == "xoxb-test"
    assert config.loom_alerts.slack.channel == "C0123ABCD"


def _clear_hub_env(monkeypatch) -> None:
    for name in (*LOOM_ENV, *HUB_ENV):
        monkeypatch.delenv(name, raising=False)


def test_cluster_urls_and_hub_auth_from_environment(monkeypatch):
    _clear_hub_env(monkeypatch)
    monkeypatch.setenv("MARIN_FINELOG_URL", "https://finelog.oa.dev/\n")
    monkeypatch.setenv("MARIN_IRIS_URL", "https://iris.oa.dev/\n")
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "client-id.access\n")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "client-secret\n")
    monkeypatch.setenv("FINELOG_BEARER_TOKEN", "bearer-tok\n")

    config = BridgeConfig.from_environment()
    clusters = {cluster.name: cluster for cluster in config.clusters}

    assert clusters["marin"].finelog_url == "https://finelog.oa.dev"
    assert clusters["marin"].iris_url == "https://iris.oa.dev"
    assert clusters["marin-dev"].finelog_url is None
    assert clusters["marin-dev"].iris_url is None
    assert config.cf_access_credentials == CloudflareAccessCredentials("client-id.access", "client-secret")
    assert config.finelog_auth == StaticFinelogAuth("bearer-tok")


def test_finelog_ed25519_signing_key_from_environment(monkeypatch):
    _clear_hub_env(monkeypatch)
    monkeypatch.setenv("FINELOG_SIGNING_KEY", "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----\n")
    monkeypatch.setenv("FINELOG_SIGNING_ISSUER", "grafana-cw\n")

    config = BridgeConfig.from_environment()

    assert config.finelog_auth == Ed25519FinelogAuth(
        "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----",
        issuer="grafana-cw",
    )


def test_invalid_hub_auth_and_url_config_fails_fast(monkeypatch):
    _clear_hub_env(monkeypatch)
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "only-id")
    with pytest.raises(ValueError, match="CF_ACCESS_CLIENT_SECRET"):
        BridgeConfig.from_environment()

    _clear_hub_env(monkeypatch)
    monkeypatch.setenv("FINELOG_BEARER_TOKEN", "tok")
    monkeypatch.setenv("FINELOG_SIGNING_KEY", "pem")
    with pytest.raises(ValueError, match="FINELOG_BEARER_TOKEN"):
        BridgeConfig.from_environment()

    _clear_hub_env(monkeypatch)
    monkeypatch.setenv("MARIN_IRIS_URL", "iris.oa.dev")
    with pytest.raises(ValueError, match="http:// or https://"):
        BridgeConfig.from_environment()
