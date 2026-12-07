# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Authenticated HTTP client helpers for Marina's command line."""

from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import requests
from rigging.auth import (
    MARIN_DESKTOP_OAUTH_CLIENT,
    IapCredentialsUnavailable,
    IapLoginRequired,
    IapServiceAccountTokenProvider,
    TokenProvider,
)
from rigging.credential_store import credentials_dir
from rigging.credentials import iap_edge_provider

from marina.applets import AppletPackage, read_applet_package

DEFAULT_MARINA_URL = "https://marina.oa.dev"
DEFAULT_TIMEOUT = 60
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
AppletQuery = Callable[[str, dict[str, Any]], dict[str, Any]]


class MarinaRequestError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"Marina request failed ({status_code}): {detail}")
        self.status_code = status_code


def _cached_login_provider() -> TokenProvider | None:
    provider = iap_edge_provider("marin")
    if provider is not None:
        return provider
    for path in sorted(credentials_dir().glob("*.json")):
        candidate = iap_edge_provider(path.stem)
        if candidate is not None:
            return candidate
    return None


def marina_token_provider() -> TokenProvider:
    """Resolve an expiring-token provider for reuse across a sequence of requests."""
    return _cached_login_provider() or IapServiceAccountTokenProvider(MARIN_DESKTOP_OAUTH_CLIENT.client_id)


def bearer_token(provider: TokenProvider | None = None) -> str:
    """Return an IAP token from a cached Marin login or ambient service account."""
    provider = provider if provider is not None else marina_token_provider()
    try:
        token = provider.get_token()
    except (IapCredentialsUnavailable, IapLoginRequired) as error:
        raise RuntimeError(f"{error}; human callers should run `iris login`") from error
    if not token:
        raise RuntimeError("could not obtain an IAP token for Marina")
    return token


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
    response = _marina_response(
        service_url,
        method,
        path,
        json_body=json_body,
        payload=payload,
        params=params,
        session=session,
        token_provider=token_provider,
    )
    if response.status_code >= 400:
        raise _request_error(response)
    if response.status_code == 204:
        return None
    return response.json()


def marina_download(
    service_url: str,
    path: str,
    *,
    session: requests.Session | None = None,
    token_provider: TokenProvider | None = None,
) -> tuple[bytes, str | None]:
    """Fetch raw bytes with the response's ETag, for digest-bound downloads."""
    response = _marina_response(service_url, "GET", path, session=session, token_provider=token_provider)
    if response.status_code >= 400:
        raise _request_error(response)
    return response.content, response.headers.get("ETag")


def _marina_response(
    service_url: str,
    method: str,
    path: str,
    *,
    json_body: object | None = None,
    payload: bytes | None = None,
    params: dict[str, object] | None = None,
    session: requests.Session | None = None,
    token_provider: TokenProvider | None = None,
) -> requests.Response:
    service_url = service_url.rstrip("/")
    headers: dict[str, str] = {}
    if payload is not None:
        headers["Content-Type"] = "application/gzip"
    host = urlparse(service_url).hostname
    if host not in LOCAL_HOSTS:
        headers["Authorization"] = f"Bearer {bearer_token(token_provider)}"
    request = session.request if session is not None else requests.request
    return request(
        method,
        service_url + path,
        params=params,
        json=json_body,
        data=payload,
        headers=headers,
        timeout=DEFAULT_TIMEOUT,
    )


def _request_error(response: requests.Response) -> MarinaRequestError:
    detail = (
        response.json().get("detail", response.text)
        if "json" in response.headers.get("content-type", "")
        else response.text
    )
    return MarinaRequestError(response.status_code, str(detail))


def applet_query(
    service_url: str,
    applet_id: str,
    *,
    session: requests.Session | None = None,
    token_provider: TokenProvider | None = None,
    read_only: bool = False,
) -> AppletQuery:
    """Return a SQL client for an applet, sharing caller-owned transport and refreshing tokens.

    With ``read_only``, every query posts the read-only mode and refuses responses the
    server did not execute read-only: an older server that ignored the flag would
    otherwise downgrade the transport to its writable path silently.
    """
    details = marina_request(
        service_url,
        "GET",
        f"/api/marina/applets/{applet_id}",
        session=session,
        token_provider=token_provider,
    )
    assert isinstance(details, dict)
    parsed = urlparse(details["authenticated_url"])
    origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.netloc else service_url.rstrip("/")

    def query(sql: str, parameters: dict[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {"sql": sql, "parameters": parameters}
        if read_only:
            body["read_only"] = True
        result = marina_request(
            origin,
            "POST",
            f"/a/{applet_id}/query",
            json_body=body,
            session=session,
            token_provider=token_provider,
        )
        assert isinstance(result, dict)
        if read_only and result.get("read_only") is not True:
            raise ValueError(f"server did not execute the query read-only: {result.get('read_only')!r}")
        return result

    return query


def applet_package(
    service_url: str,
    applet_id: str,
    version: int,
    *,
    session: requests.Session | None = None,
    token_provider: TokenProvider | None = None,
) -> AppletPackage:
    """Fetch one stored package revision and prove its bytes match the registered digest.

    The server serves only digest-verified stored packages and stamps the ETag
    with the recorded digest; re-deriving the digest from the received bytes
    proves a truncated or tampered transport cannot pass for the registered
    package.
    """
    payload, etag = marina_download(
        service_url,
        f"/api/marina/applets/{applet_id}/v/{version}/package",
        session=session,
        token_provider=token_provider,
    )
    package = read_applet_package(payload)
    if etag is None or etag.strip('"') != package.digest.hex():
        raise MarinaRequestError(502, "served package bytes do not match the recorded package digest")
    return package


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
