# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import time
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import google.auth.impersonated_credentials
import jwt
import pytest
import requests
from marina.client import MarinaRequestError, applet_query, marina_request
from rigging.auth import CF_ACCESS_CLIENT_ID_HEADER, CF_ACCESS_CLIENT_SECRET_HEADER, CF_ACCESS_TOKEN_HEADER


class RotatingTokens:
    def __init__(self, tokens: Iterator[str]):
        self.tokens = tokens

    def get_token(self) -> str:
        return next(self.tokens)


def test_shared_transport_preserves_auth_rotation_payload_and_error_detail(monkeypatch):
    observed = []

    def send(_session, request, **_kwargs):
        observed.append(request)
        response = requests.Response()
        response.status_code = 422 if request.url.endswith("/failure") else 200
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(
            {"detail": "invalid query"} if response.status_code == 422 else {"row_count": 1}
        ).encode()
        return response

    # Capture the prepared HTTP request at the network boundary.
    monkeypatch.setattr(requests.Session, "send", send)
    provider = RotatingTokens(iter(("first-token", "renewed-token", "renewed-token")))
    with requests.Session() as session:
        first = marina_request(
            "https://marina.example",
            "POST",
            "/query",
            json_body={"sql": "SELECT :value", "parameters": {"value": 7}},
            session=session,
            token_provider=provider,
        )
        second = marina_request("https://marina.example", "GET", "/overview", session=session, token_provider=provider)
        with pytest.raises(MarinaRequestError, match="invalid query") as error:
            marina_request("https://marina.example", "GET", "/failure", session=session, token_provider=provider)
    assert first == second == {"row_count": 1}
    assert [request.headers["Authorization"] for request in observed] == [
        "Bearer first-token",
        "Bearer renewed-token",
        "Bearer renewed-token",
    ]
    assert json.loads(observed[0].body) == {"sql": "SELECT :value", "parameters": {"value": 7}}
    assert error.value.status_code == 422


def test_local_request_does_not_send_shared_credentials(monkeypatch):
    observed = []

    def send(_session, request, **_kwargs):
        observed.append(request)
        response = requests.Response()
        response.status_code = 204
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    with requests.Session() as session:
        result = marina_request(
            "http://127.0.0.1:8080",
            "POST",
            "/upload",
            payload=b"package",
            session=session,
            token_provider=RotatingTokens(iter(())),
        )
    assert result is None
    assert "Authorization" not in observed[0].headers
    assert observed[0].headers["Content-Type"] == "application/gzip"
    assert observed[0].body == b"package"


def test_marina_uses_its_workload_identity_without_replacing_ambient_adc(monkeypatch, tmp_path):
    iris_file = str(tmp_path / "iris.json")
    marina_file = str(tmp_path / "marina.json")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", iris_file)
    monkeypatch.setenv("MARINA_GOOGLE_APPLICATION_CREDENTIALS", marina_file)
    credentials = MagicMock(spec=google.auth.impersonated_credentials.Credentials)

    def load(filename, **kwargs):
        assert filename == marina_file
        assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == iris_file
        return credentials, "project"

    def mint(identity, *, target_audience, include_email):
        assert identity is credentials
        assert target_audience and include_email
        return SimpleNamespace(token="marina-id-token", refresh=lambda _request: None)

    def send(_session, request, **_kwargs):
        assert request.headers["Authorization"] == "Bearer marina-id-token"
        response = requests.Response()
        response.status_code = 204
        return response

    monkeypatch.setattr("google.auth.load_credentials_from_file", load)
    monkeypatch.setattr("google.auth.impersonated_credentials.IDTokenCredentials", mint)
    monkeypatch.setattr("google.auth.jwt.decode", lambda *_args, **_kwargs: {"exp": time.time() + 3600})
    monkeypatch.setattr("google.oauth2.id_token.fetch_id_token", lambda *_: "ambient-id-token")
    monkeypatch.setattr(requests.Session, "send", send)

    assert marina_request("https://marina.example", "GET", "/overview") is None
    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == iris_file


@pytest.mark.parametrize(
    "authenticated_url,query_origin",
    [("https://applet.example/a/catalog", "https://applet.example"), ("/a/catalog", "https://marina.example")],
)
def test_applet_queries_follow_authenticated_origin_and_refresh_shared_credentials(
    monkeypatch, authenticated_url, query_origin
):
    observed = []

    def send(_session, request, **_kwargs):
        observed.append(request)
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(
            {"authenticated_url": authenticated_url} if request.method == "GET" else {"rows": [{"value": 7}]}
        ).encode()
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    provider = RotatingTokens(iter(("lookup-token", "first-query-token", "renewed-query-token")))
    with requests.Session() as session:
        session.headers["X-Catalog-Client"] = "shared-session"
        query = applet_query("https://marina.example/", "catalog", session=session, token_provider=provider)
        assert query("SELECT :value", {"value": 7}) == {"rows": [{"value": 7}]}
        assert query("SELECT :next", {"next": 8}) == {"rows": [{"value": 7}]}

    assert [request.url for request in observed] == [
        "https://marina.example/api/marina/applets/catalog",
        query_origin + "/a/catalog/query",
        query_origin + "/a/catalog/query",
    ]
    assert [request.headers["Authorization"] for request in observed] == [
        "Bearer lookup-token",
        "Bearer first-query-token",
        "Bearer renewed-query-token",
    ]
    assert all(request.headers["X-Catalog-Client"] == "shared-session" for request in observed)
    assert [json.loads(request.body) for request in observed[1:]] == [
        {"sql": "SELECT :value", "parameters": {"value": 7}},
        {"sql": "SELECT :next", "parameters": {"next": 8}},
    ]


def test_marina_request_prefers_cf_access_service_token_headers(monkeypatch):
    observed = []

    def send(_session, request, **_kwargs):
        observed.append(request)
        response = requests.Response()
        response.status_code = 204
        return response

    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "svc-id.access")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "svc-secret")
    monkeypatch.delenv("MARINA_GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr(requests.Session, "send", send)

    assert marina_request("https://marina.example", "GET", "/api/marina/me") is None
    assert observed[0].headers[CF_ACCESS_CLIENT_ID_HEADER] == "svc-id.access"
    assert observed[0].headers[CF_ACCESS_CLIENT_SECRET_HEADER] == "svc-secret"
    assert "Authorization" not in observed[0].headers


def test_marina_request_uses_cf_access_token_and_surfaces_login_hint(monkeypatch):
    observed = []
    valid_jwt = jwt.encode({"exp": int(time.time()) + 3600}, "x" * 32, algorithm="HS256")

    def fake_run(args, **_kwargs):
        assert args == ["cloudflared", "access", "token", "-app=https://marina.example"]
        return subprocess.CompletedProcess(args, 0, stdout=f"{valid_jwt}\n", stderr="")

    def send(_session, request, **_kwargs):
        observed.append(request)
        response = requests.Response()
        response.status_code = 204
        return response

    for name in (
        "CF_ACCESS_CLIENT_ID",
        "CF_ACCESS_CLIENT_SECRET",
        "MARINA_GOOGLE_APPLICATION_CREDENTIALS",
        "MARINA_AUTH_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("rigging.auth.subprocess.run", fake_run)
    monkeypatch.setattr(requests.Session, "send", send)

    assert marina_request("https://marina.example/echo/api", "GET", "/wiki") is None
    assert observed[0].headers[CF_ACCESS_TOKEN_HEADER] == valid_jwt
    assert "Authorization" not in observed[0].headers

    monkeypatch.setattr(
        "rigging.auth.subprocess.run",
        lambda args, **_kwargs: subprocess.CompletedProcess(args, 1, stdout="", stderr="not logged in"),
    )
    with pytest.raises(RuntimeError, match=r"cloudflared access login https://marina\.example"):
        marina_request("https://marina.example", "GET", "/wiki")
