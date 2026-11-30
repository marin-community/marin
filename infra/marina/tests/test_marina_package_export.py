# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The package export serves registered bytes, and clients prove what they received.

File serving exposes dist assets only; a caller on a host without database
credentials (the release guard on 02a) fetches the immutable released package
through this contract. The ETag carries the digest the store verified, and the
client re-derives the digest from the received bytes, so the round trip ends
with proof that the bytes at hand decode to the registered package.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient
from marina.applets import (
    AppletStore,
    package_applet,
    package_bytes,
    read_applet_package,
)
from marina.client import MarinaRequestError, applet_package
from marina.database_setup import ensure_applet_provisioning
from marina.db import UrlDatabase
from marina.server import MarinaConfig, create_app
from marina.testing import isolated_database

DEMO_APPLET = Path(__file__).parents[1] / "examples" / "problem-set-app"


@pytest.fixture()
def isolated_url(database_url: str) -> Iterator[str]:
    with isolated_database(database_url) as url:
        yield url


@pytest.fixture()
def store(tmp_path: Path, isolated_url: str) -> Iterator[AppletStore]:
    applet_store = AppletStore(UrlDatabase(isolated_url))
    ensure_applet_provisioning(applet_store.engine)
    applet_store.migrate()
    try:
        yield applet_store
    finally:
        applet_store.close()


@pytest.fixture()
def client(tmp_path: Path, isolated_url: str) -> Iterator[TestClient]:
    database = UrlDatabase(isolated_url)
    applet_store = AppletStore(database)
    ensure_applet_provisioning(applet_store.engine)
    applet_store.migrate()
    config = MarinaConfig(data_root=str(tmp_path / "data"), iap_audience=None, database=database)
    with TestClient(create_app(config), client=("127.0.0.1", 40000)) as test_client:
        yield test_client
    applet_store.close()


@pytest.fixture()
def published(client: TestClient, store: AppletStore) -> tuple[str, int, bytes]:
    payload = package_applet(DEMO_APPLET)
    registered = read_applet_package(payload)
    published = client.post("/api/marina/applets", content=payload).json()
    return published["id"], published["version"], registered.digest


def test_export_serves_the_registered_package(client: TestClient, published: tuple[str, int, bytes]) -> None:
    applet_id, version, digest = published
    response = client.get(f"/api/marina/applets/{applet_id}/v/{version}/package")
    assert response.status_code == 200
    assert response.headers["ETag"] == f'"{digest.hex()}"'
    served = read_applet_package(response.content)
    assert served.digest == digest
    assert served.files == read_applet_package(package_applet(DEMO_APPLET)).files


def test_export_refuses_unknown_revisions(client: TestClient, published: tuple[str, int, bytes]) -> None:
    applet_id, _version, _digest = published
    assert client.get(f"/api/marina/applets/{applet_id}/v/99/package").status_code == 404
    assert client.get("/api/marina/applets/00000000-0000-0000-0000-00000000000e/v/1/package").status_code == 404


def test_package_serialization_is_deterministic(published: tuple[str, int, bytes]) -> None:
    _applet_id, _version, digest = published
    package = read_applet_package(package_applet(DEMO_APPLET))
    first, second = package_bytes(package), package_bytes(package)
    assert first == second
    assert read_applet_package(first).digest == digest


class StaticToken:
    def __init__(self, token: str = "token"):
        self.token = token

    def get_token(self) -> str:
        return self.token


class StaticTransport:
    """One canned response for the client's network boundary."""

    def __init__(self, payload: bytes, etag: str | None):
        self.payload = payload
        self.etag = etag
        self.seen_headers: list[dict[str, str]] = []

    def send(self, _session, request, **_kwargs):
        self.seen_headers.append(dict(request.headers))
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "application/x-tar"
        if self.etag is not None:
            response.headers["ETag"] = self.etag
        response._content = self.payload
        return response

    def patched(self):
        transport = self

        def send(_session, request, **_kwargs):
            return transport.send(None, request)

        return send


def test_client_proves_received_bytes_against_the_etag(
    monkeypatch: pytest.MonkeyPatch, published: tuple[str, int, bytes]
) -> None:
    applet_id, version, digest = published
    payload = package_bytes(read_applet_package(package_applet(DEMO_APPLET)))
    transport = StaticTransport(payload, f'"{digest.hex()}"')
    monkeypatch.setattr(requests.Session, "send", transport.patched())
    package = applet_package(
        "https://marina.example",
        applet_id,
        version,
        token_provider=StaticToken(),
    )
    assert package.digest == digest
    assert transport.seen_headers[0]["Authorization"] == "Bearer token"

    middle = len(payload) // 2
    body = payload[:middle] + bytes([payload[middle] ^ 0xFF]) + payload[middle + 1 :]
    tampered = StaticTransport(body, f'"{digest.hex()}"')
    monkeypatch.setattr(requests.Session, "send", tampered.patched())
    with pytest.raises(MarinaRequestError, match="do not match"):
        applet_package("https://marina.example", applet_id, version, token_provider=StaticToken())

    untagged = StaticTransport(payload, None)
    monkeypatch.setattr(requests.Session, "send", untagged.patched())
    with pytest.raises(MarinaRequestError, match="do not match"):
        applet_package("https://marina.example", applet_id, version, token_provider=StaticToken())


def test_client_reports_export_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def send(_session, _request, **_kwargs):
        response = requests.Response()
        response.status_code = 404
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps({"detail": "applet or revision not found"}).encode()
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    with pytest.raises(MarinaRequestError, match="applet or revision not found"):
        applet_package("https://marina.example", "00000000-0000-0000-0000-00000000000e", 1, token_provider=StaticToken())
