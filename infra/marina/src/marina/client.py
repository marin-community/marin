# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Authenticated HTTP client helpers for Marina's command line."""

import os
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import requests
from rigging.auth import (
    CF_ACCESS_TOKEN_HEADER,
    MARIN_DESKTOP_OAUTH_CLIENT,
    CfAccessLoginRequired,
    CfAccessServiceTokenInjector,
    CfAccessTokenProvider,
    IapCredentialsUnavailable,
    IapLoginRequired,
    IapServiceAccountTokenProvider,
    TokenProvider,
)
from rigging.credential_store import credentials_dir
from rigging.credentials import iap_edge_provider

DEFAULT_MARINA_URL = "https://marina.oa.dev"
DEFAULT_TIMEOUT = 60
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
MARINA_AUTH_MODE_ENV = "MARINA_AUTH_MODE"
MARINA_GOOGLE_APPLICATION_CREDENTIALS_ENV = "MARINA_GOOGLE_APPLICATION_CREDENTIALS"
AppletQuery = Callable[[str, dict[str, Any]], dict[str, Any]]


class MarinaRequestError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"Marina request failed ({status_code}): {detail}")
        self.status_code = status_code


def service_origin(service_url: str) -> str:
    """Return ``scheme://netloc`` for a Marina URL."""
    parsed = urlparse(service_url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return service_url.rstrip("/")


def _cached_login_provider() -> TokenProvider | None:
    provider = iap_edge_provider("marin")
    if provider is not None:
        return provider
    for path in sorted(credentials_dir().glob("*.json")):
        candidate = iap_edge_provider(path.stem)
        if candidate is not None:
            return candidate
    return None


def _iap_explicitly_configured() -> bool:
    return bool(os.environ.get(MARINA_GOOGLE_APPLICATION_CREDENTIALS_ENV)) or (
        os.environ.get(MARINA_AUTH_MODE_ENV, "").strip().lower() == "iap"
    )


def _iap_token_provider() -> TokenProvider:
    if credentials_file := os.environ.get(MARINA_GOOGLE_APPLICATION_CREDENTIALS_ENV):
        return IapServiceAccountTokenProvider(MARIN_DESKTOP_OAUTH_CLIENT.client_id, credentials_file=credentials_file)
    return _cached_login_provider() or IapServiceAccountTokenProvider(MARIN_DESKTOP_OAUTH_CLIENT.client_id)


def _cf_access_token_provider(service_url: str) -> CfAccessTokenProvider:
    origin = service_origin(service_url)
    return CfAccessTokenProvider(origin, login_hint=f"run `cloudflared access login {origin}`")


def marina_token_provider(service_url: str = DEFAULT_MARINA_URL) -> TokenProvider:
    """Resolve an expiring-token provider for reuse across a sequence of requests."""
    if _iap_explicitly_configured():
        return _iap_token_provider()
    return _cf_access_token_provider(service_url)


def bearer_token(provider: TokenProvider | None = None, *, service_url: str = DEFAULT_MARINA_URL) -> str:
    """Return a token from the given provider, CF Access, or explicitly configured IAP."""
    provider = provider if provider is not None else marina_token_provider(service_url)
    try:
        token = provider.get_token()
    except CfAccessLoginRequired as error:
        raise RuntimeError(str(error)) from error
    except (IapCredentialsUnavailable, IapLoginRequired) as error:
        raise RuntimeError(f"{error}; human callers should run `iris login`") from error
    if not token:
        raise RuntimeError("could not obtain an authentication token for Marina")
    return token


def auth_headers(
    service_url: str = DEFAULT_MARINA_URL,
    *,
    token_provider: TokenProvider | None = None,
) -> dict[str, str]:
    """Return HTTP auth headers for Marina, or ``{}`` for loopback hosts even when a provider is given.

    Outside loopback, uses ``token_provider`` when supplied, otherwise Cloudflare Access
    service-token headers, explicit IAP bearer auth, or a ``cloudflared`` user token.
    """
    if urlparse(service_url).hostname in LOCAL_HOSTS:
        return {}
    if token_provider is not None:
        token = bearer_token(token_provider, service_url=service_url)
        if isinstance(token_provider, CfAccessTokenProvider):
            return {CF_ACCESS_TOKEN_HEADER: token}
        return {"Authorization": f"Bearer {token}"}
    if service_headers := CfAccessServiceTokenInjector().headers():
        return service_headers
    if _iap_explicitly_configured():
        return {"Authorization": f"Bearer {bearer_token(_iap_token_provider(), service_url=service_url)}"}
    token = bearer_token(_cf_access_token_provider(service_url), service_url=service_url)
    return {CF_ACCESS_TOKEN_HEADER: token}


def marina_request(
    service_url: str,
    method: str,
    path: str,
    *,
    json_body: object | None = None,
    payload: bytes | None = None,
    params: dict[str, object] | None = None,
    session: requests.Session | None = None,
    token_provider: TokenProvider | None = None,
) -> object | None:
    """Call Marina, optionally reusing a caller-owned transport and token provider."""
    service_url = service_url.rstrip("/")
    headers: dict[str, str] = {}
    if payload is not None:
        headers["Content-Type"] = "application/gzip"
    headers.update(auth_headers(service_url, token_provider=token_provider))
    request = session.request if session is not None else requests.request
    response = request(
        method,
        service_url + path,
        params=params,
        json=json_body,
        data=payload,
        headers=headers,
        timeout=DEFAULT_TIMEOUT,
    )
    if response.status_code >= 400:
        detail = (
            response.json().get("detail", response.text)
            if "json" in response.headers.get("content-type", "")
            else response.text
        )
        raise MarinaRequestError(response.status_code, str(detail))
    if response.status_code == 204:
        return None
    return response.json()


def applet_origin(service_url: str, authenticated_url: str) -> str:
    """Return the applet's authenticated origin, using the service for relative URLs."""
    parsed = urlparse(authenticated_url)
    return f"{parsed.scheme}://{parsed.netloc}" if parsed.netloc else service_url.rstrip("/")


def applet_query(
    service_url: str,
    applet_id: str,
    *,
    session: requests.Session | None = None,
    token_provider: TokenProvider | None = None,
) -> AppletQuery:
    """Return a SQL client for an applet, sharing caller-owned transport and refreshing tokens."""
    details = marina_request(
        service_url,
        "GET",
        f"/api/marina/applets/{applet_id}",
        session=session,
        token_provider=token_provider,
    )
    assert isinstance(details, dict)
    origin = applet_origin(service_url, details["authenticated_url"])

    def query(sql: str, parameters: dict[str, Any]) -> dict[str, Any]:
        result = marina_request(
            origin,
            "POST",
            f"/a/{applet_id}/query",
            json_body={"sql": sql, "parameters": parameters},
            session=session,
            token_provider=token_provider,
        )
        assert isinstance(result, dict)
        return result

    return query


def publish_applet(
    service_url: str,
    payload: bytes,
    applet_id: str | None = None,
    base_version: int | None = None,
    mode: str | None = None,
) -> dict[str, object]:
    """Publish an applet archive and return Marina's structured response."""
    path = "/api/marina/applets" + (f"/{applet_id}" if applet_id is not None else "")
    value = marina_request(
        service_url,
        "POST",
        path,
        params={key: value for key, value in {"base_version": base_version, "mode": mode}.items() if value is not None}
        or None,
        payload=payload,
    )
    if not isinstance(value, dict):
        raise RuntimeError("Marina returned a non-object publish response")
    return value
