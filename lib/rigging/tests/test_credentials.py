# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolution-order behavior for ``credentials_for`` and the interceptor chain."""

import pytest
from rigging import credentials as creds
from rigging.auth import (
    CF_ACCESS_CLIENT_ID_ENV,
    CF_ACCESS_CLIENT_ID_HEADER,
    CF_ACCESS_CLIENT_SECRET_ENV,
    CF_ACCESS_CLIENT_SECRET_HEADER,
    CF_ACCESS_JWT_ASSERTION_HEADER,
    MARIN_DESKTOP_OAUTH_CLIENT,
    BearerTokenInjector,
    CfAccessServiceTokenInjector,
    CfAccessTokenInjector,
    CfAccessTokenProvider,
    IapRefreshTokenProvider,
    IapServiceAccountTokenProvider,
    StaticTokenProvider,
)
from rigging.cluster_manifest import AuthProvider, CfAccessAuth, ClusterAuth, IapAuth
from rigging.credential_store import CredentialRecord
from rigging.credentials import ClientCredentials, credentials_for


@pytest.fixture(autouse=True)
def _no_real_store(monkeypatch):
    """Default: no cached login and no env override, so each test sets its own."""
    monkeypatch.delenv(creds.MARIN_CLUSTER_TOKEN_ENV, raising=False)
    monkeypatch.setattr(creds, "load_credentials", lambda cluster: None)


def _record(**kw) -> CredentialRecord:
    base = dict(cluster="marin", endpoint="https://iris")
    base.update(kw)
    return CredentialRecord(**base)


def _iap_auth(**kw) -> ClusterAuth:
    return ClusterAuth(AuthProvider.IAP, iap=IapAuth(url="https://iris", **kw))


def test_env_override_sets_token_provider(monkeypatch):
    # $MARIN_CLUSTER_TOKEN is the sole app-token source: an explicit bearer for
    # CI / headless runs. The controller mints no user token otherwise.
    monkeypatch.setenv(creds.MARIN_CLUSTER_TOKEN_ENV, "env-tok")
    c = credentials_for("marin", _iap_auth())
    assert isinstance(c.token_provider, StaticTokenProvider)
    assert c.token_provider.get_token() == "env-tok"


def test_iap_cluster_has_no_ambient_authorization_bearer():
    # Pure-IAP: the controller mints no user token, so with no env override there is
    # no Authorization bearer — auth rides on the IAP edge (Proxy-Authorization).
    c = credentials_for("marin", _iap_auth())
    assert c.token_provider is None


def test_iap_edge_prefers_cached_refresh_over_service_account(monkeypatch):
    monkeypatch.setattr(creds, "load_credentials", lambda cluster: _record(edge_refresh_token="refresh"))
    c = credentials_for("marin", _iap_auth(programmatic_audiences=("aud",)))
    assert isinstance(c.iap_provider, IapRefreshTokenProvider)


def test_iap_edge_falls_back_to_service_account_for_ci():
    c = credentials_for("marin", _iap_auth(programmatic_audiences=("aud",)))
    assert isinstance(c.iap_provider, IapServiceAccountTokenProvider)
    assert c.iap_provider._audience == "aud"


def test_iap_edge_service_account_falls_back_to_desktop_client_when_no_programmatic_audience():
    # With no programmatic audience configured, the edge path still mints a token
    # using the desktop client id rather than attaching none (which IAP rejects with
    # 401). Regression guard for the cross-lane CI auth outage (#6936 and siblings).
    c = credentials_for("marin", _iap_auth())
    assert isinstance(c.iap_provider, IapServiceAccountTokenProvider)
    assert c.iap_provider._audience == MARIN_DESKTOP_OAUTH_CLIENT.client_id


def test_iap_edge_desktop_fallback_honors_configured_desktop_client():
    # A cluster overriding the desktop OAuth client falls back to its id, not the
    # Marin default.
    c = credentials_for(
        "marin",
        _iap_auth(desktop_oauth_client_id="custom-desktop.apps.googleusercontent.com", desktop_oauth_client_secret="s"),
    )
    assert c.iap_provider._audience == "custom-desktop.apps.googleusercontent.com"


def test_none_cluster_attaches_nothing():
    c = credentials_for("local", ClusterAuth(AuthProvider.NONE))
    assert c.token_provider is None and c.iap_provider is None
    assert c.interceptors() == ()


def test_interceptors_map_providers_to_headers():
    c = ClientCredentials(token_provider=StaticTokenProvider("a"), iap_provider=StaticTokenProvider("e"))
    chain = c.interceptors()
    assert [i.header for i in chain] == ["authorization", "proxy-authorization"]
    assert all(isinstance(i, BearerTokenInjector) for i in chain)


def test_headers_both_providers_uses_the_interceptor_header_names():
    c = ClientCredentials(token_provider=StaticTokenProvider("a"), iap_provider=StaticTokenProvider("e"))
    assert c.headers() == {"authorization": "Bearer a", "proxy-authorization": "Bearer e"}


def test_headers_absent_or_empty_provider_omits_the_header():
    assert ClientCredentials().headers() == {}
    assert ClientCredentials(iap_provider=StaticTokenProvider("")).headers() == {}
    assert ClientCredentials(iap_provider=StaticTokenProvider("e")).headers() == {"proxy-authorization": "Bearer e"}


def test_headers_repeated_calls_mint_a_fresh_token_each_time():
    class Rotating:
        def __init__(self):
            self.calls = 0

        def get_token(self) -> str | None:
            self.calls += 1
            return f"t{self.calls}"

    c = ClientCredentials(iap_provider=Rotating())
    assert c.headers()["proxy-authorization"] == "Bearer t1"
    assert c.headers()["proxy-authorization"] == "Bearer t2"


def test_cf_access_credentials_prefer_service_token_over_cloudflared(monkeypatch):
    monkeypatch.setenv(CF_ACCESS_CLIENT_ID_ENV, "cid-123")
    monkeypatch.setenv(CF_ACCESS_CLIENT_SECRET_ENV, "csec-456")
    auth = ClusterAuth(AuthProvider.CF_ACCESS, cf_access=CfAccessAuth(url="https://iris-hub.oa.dev"))
    c = credentials_for("hub", auth)
    assert c.cf_access_service_token == ("cid-123", "csec-456")
    assert c.cf_access_provider is None
    assert c.headers() == {
        CF_ACCESS_CLIENT_ID_HEADER: "cid-123",
        CF_ACCESS_CLIENT_SECRET_HEADER: "csec-456",
    }
    chain = c.interceptors()
    assert len(chain) == 1 and isinstance(chain[0], CfAccessServiceTokenInjector)


def test_cf_access_credentials_fall_back_to_cloudflared_token(monkeypatch):
    monkeypatch.delenv(CF_ACCESS_CLIENT_ID_ENV, raising=False)
    monkeypatch.delenv(CF_ACCESS_CLIENT_SECRET_ENV, raising=False)
    auth = ClusterAuth(AuthProvider.CF_ACCESS, cf_access=CfAccessAuth(url="https://iris-hub.oa.dev"))
    c = credentials_for("hub", auth)
    assert c.cf_access_service_token is None
    assert isinstance(c.cf_access_provider, CfAccessTokenProvider)
    chain = c.interceptors()
    assert len(chain) == 1 and isinstance(chain[0], CfAccessTokenInjector)

    static_cf = ClientCredentials(cf_access_provider=StaticTokenProvider("cf.jwt.tok"))
    assert static_cf.headers() == {CF_ACCESS_JWT_ASSERTION_HEADER: "cf.jwt.tok"}
