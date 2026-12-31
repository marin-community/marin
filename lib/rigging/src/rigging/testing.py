# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test-support doubles for services built on rigging's auth stack.

Shipped alongside the library (not under ``tests/``) so both rigging's own suite
and downstream consumers such as iris import one copy rather than each carrying
its own.
"""

import json
import threading
import urllib.parse
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import pytest

from rigging import telemetry
from rigging.openbao import DEFAULT_OPENBAO_HUMAN_ROLE, IRIS_TASK_OPENBAO_ROLE, MAX_RESPONSE_BYTES
from rigging.server_auth import VerifiedIdentity


class MockVerifier:
    """Deterministic :class:`~rigging.server_auth.TokenVerifier` double: maps fixed tokens to identities.

    A stand-in for a real service verifier (which checks JWTs it signed) in tests
    that only need a bearer token to resolve to a known user. Not a production auth
    mechanism.

    Args:
        tokens: Mapping of token string to username. Every user gets role ``"user"``.
    """

    def __init__(self, tokens: dict[str, str]):
        self._tokens = tokens

    def verify(self, token: str) -> VerifiedIdentity:
        user = self._tokens.get(token)
        if user is None:
            raise ValueError("Invalid token")
        return VerifiedIdentity(user_id=user, role="user")


class _TelemetryResponse:
    status_code = 200

    def __init__(self, batch_id: str) -> None:
        self._batch_id = batch_id
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, object]:
        return {"batch_id": self._batch_id, "status": "accepted"}


class RecordingTelemetryTransport:
    """Capture telemetry records and return valid acknowledgements in tests."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.resources: list[dict[str, Any]] = []
        self.condition = threading.Condition()

    def post(self, endpoint: str, body: bytes, batch_id: str, timeout: tuple[float, float]) -> _TelemetryResponse:
        del endpoint, timeout
        payload = json.loads(body)
        with self.condition:
            self.records.extend(payload["records"])
            self.resources.append(payload["resource"])
            self.condition.notify_all()
        return _TelemetryResponse(batch_id)

    def close(self) -> None:
        pass

    def wait_for(self, count: int) -> list[dict[str, Any]]:
        with self.condition:
            assert self.condition.wait_for(lambda: len(self.records) >= count, timeout=5)
            return list(self.records)

    def record(self, name: str, attributes: Mapping[str, str]) -> dict[str, Any]:
        def matches(record: dict[str, Any]) -> bool:
            record_attributes = cast(dict[str, str], record["attributes"])
            return record["name"] == name and all(
                record_attributes.get(key) == value for key, value in attributes.items()
            )

        with self.condition:
            assert self.condition.wait_for(lambda: any(matches(record) for record in self.records), timeout=5)
            return [record for record in self.records if matches(record)][-1]

    def wait_for_value(self, name: str, attributes: Mapping[str, str], expected: float) -> None:
        with self.condition:
            assert self.condition.wait_for(
                lambda: any(
                    record["name"] == name
                    and record["value"] == expected
                    and all(
                        cast(dict[str, str], record["attributes"]).get(key) == value for key, value in attributes.items()
                    )
                    for record in self.records
                ),
                timeout=5,
            )


def use_telemetry_transport(monkeypatch: pytest.MonkeyPatch, transport: telemetry._Transport) -> None:
    """Make the next :func:`rigging.telemetry.configure` send its batches to ``transport``, not over HTTP."""
    monkeypatch.setattr(telemetry, "_RequestsTransport", lambda token_provider: transport)


def nccl_ras_payload() -> dict[str, object]:
    """Return a representative NCCL verbose-status response for downstream tests."""
    return {
        "nccl_version": "2.29.1",
        "cuda_runtime_version": 13000,
        "cuda_driver_version": 13000,
        "communicators_count": 1,
        "communicators": [
            {
                "hash": "0xae94423cfbb2ef4a",
                "secondary_hash": "0xb7e7187447156001:0xb8242ed28a71381e",
                "size": 2,
                "ranks_count": 1,
                "missing_ranks_count": 1,
                "ranks": [
                    {
                        "rank": 0,
                        "host": "10.0.0.1",
                        "pid": 1234,
                        "cuda_dev": 0,
                        "nvml_dev": 3,
                        "status": {
                            "init_state": 0,
                            "async_error": 0,
                            "finalize_called": False,
                            "destroy_flag": False,
                            "abort_flag": False,
                        },
                        "collective_counts": {"AllReduce": 12},
                    }
                ],
                "missing_ranks": [
                    {
                        "rank": 1,
                        "host": "10.0.0.2",
                        "pid": 5678,
                        "cuda_dev": 0,
                        "nvml_dev": 1,
                        "status": {"unresponsive": True, "considered_dead": False},
                    }
                ],
            }
        ],
        "ras": {"collection_time_sec": 0.125, "timeouts_count": 2},
    }


class FakeOpenBaoServer:
    """In-memory HTTP fake for OpenBao JWT login, token lookup/revoke, and KV v2 operations."""

    def __init__(
        self,
        *,
        kv_data: dict[str, dict[str, Any]] | None = None,
        jwt_verifier: Callable[[str, str], tuple[str, set[str]]] | None = None,
    ) -> None:
        self.kv_data: dict[str, dict[str, Any]] = dict(kv_data) if kv_data is not None else {}
        self.active_task_tokens: dict[str, dict[str, Any]] = {}
        self.revoked_tokens: list[str] = []
        self.login_requests: list[tuple[str, dict[str, Any]]] = []
        self.transient_503_remaining: int = 0
        self.redirect_next: bool = False
        self.oversized_next: bool = False
        self.revoke_fails: bool = False
        self._jwt_verifier = jwt_verifier
        self._token_counter = 0

        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

            def _send_json(self, status: int, body: dict[str, Any] | None = None) -> None:
                raw = b"" if body is None else json.dumps(body).encode("utf-8")
                self.send_response(status)
                if raw:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if raw:
                    self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def _require_token(self) -> dict[str, Any] | None:
                token = self.headers.get("X-Vault-Token", "")
                meta = server_ref.active_task_tokens.get(token)
                if meta is None:
                    self._send_json(403, {"errors": ["permission denied"]})
                    return None
                return meta

            def _authorized_for_subpath(self, meta: dict[str, Any], subpath: str, *, write: bool = False) -> bool:
                if meta.get("admin"):
                    return True
                if subpath.startswith("tasks/users/"):
                    parts = subpath.split("/", 3)
                    return len(parts) >= 3 and parts[2] == meta["user"]
                if subpath.startswith("tasks/teams/"):
                    if write:
                        return False
                    parts = subpath.split("/", 3)
                    return len(parts) >= 3 and parts[2] in meta.get("groups", set())
                return False

            def do_POST(self) -> None:
                if server_ref.redirect_next:
                    server_ref.redirect_next = False
                    self.send_response(302)
                    self.send_header("Location", "https://evil.example.com/steal")
                    self.end_headers()
                    return
                if server_ref.transient_503_remaining > 0:
                    server_ref.transient_503_remaining -= 1
                    self._send_json(503, {"errors": ["OpenBao is sealed"]})
                    return

                path = urllib.parse.unquote(self.path)
                if path.startswith("/v1/auth/") and path.endswith("/login"):
                    auth_path = path[len("/v1/auth/") : -len("/login")]
                    body = self._read_json()
                    server_ref.login_requests.append((auth_path, body))
                    jwt_val = body.get("jwt", "")
                    role = body.get("role", "")
                    if role != IRIS_TASK_OPENBAO_ROLE:
                        self._send_json(400, {"errors": [f"role {role!r} could not be found"]})
                        return
                    if not isinstance(jwt_val, str):
                        self._send_json(403, {"errors": ["invalid jwt signature"]})
                        return
                    if server_ref._jwt_verifier is not None:
                        try:
                            user, groups = server_ref._jwt_verifier(auth_path, jwt_val)
                        except ValueError:
                            self._send_json(403, {"errors": ["invalid jwt signature"]})
                            return
                    else:
                        if not jwt_val.startswith("valid-jwt:"):
                            self._send_json(403, {"errors": ["invalid jwt signature"]})
                            return
                        _, user, raw_groups = jwt_val.split(":", 2)
                        groups = {g for g in raw_groups.split(",") if g}
                    server_ref._token_counter += 1
                    client_token = f"hvs.task-{server_ref._token_counter:04d}"
                    server_ref.active_task_tokens[client_token] = {"user": user, "role": role, "groups": groups}
                    self._send_json(200, {"auth": {"client_token": client_token, "lease_duration": 300}})
                    return

                if path == "/v1/auth/token/revoke-self":
                    token = self.headers.get("X-Vault-Token", "")
                    if server_ref.revoke_fails:
                        self._send_json(500, {"errors": ["revoke unavailable"]})
                        return
                    server_ref.active_task_tokens.pop(token, None)
                    server_ref.revoked_tokens.append(token)
                    self._send_json(204, None)
                    return

                if path.startswith("/v1/secret/data/"):
                    meta = self._require_token()
                    if meta is None:
                        return
                    subpath = path[len("/v1/secret/data/") :]
                    if not self._authorized_for_subpath(meta, subpath, write=True):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    body = self._read_json()
                    data = body.get("data")
                    if not isinstance(data, dict):
                        self._send_json(400, {"errors": ["missing data map"]})
                        return
                    server_ref.kv_data[subpath] = {str(k): str(v) for k, v in data.items()}
                    self._send_json(200, {"data": {"version": 1}})
                    return

                self._send_json(404, {"errors": ["not found"]})

            def do_DELETE(self) -> None:
                path = urllib.parse.unquote(self.path)
                if path.startswith("/v1/secret/metadata/"):
                    meta = self._require_token()
                    if meta is None:
                        return
                    subpath = path[len("/v1/secret/metadata/") :]
                    if not self._authorized_for_subpath(meta, subpath, write=True):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    server_ref.kv_data.pop(subpath, None)
                    self._send_json(204, None)
                    return
                self._send_json(404, {"errors": ["not found"]})

            def do_GET(self) -> None:
                if server_ref.redirect_next:
                    server_ref.redirect_next = False
                    self.send_response(307)
                    self.send_header("Location", "https://evil.example.com/steal")
                    self.end_headers()
                    return
                if server_ref.oversized_next:
                    server_ref.oversized_next = False
                    payload = b"{" + b"a" * (MAX_RESPONSE_BYTES + 128) + b"}"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if server_ref.transient_503_remaining > 0:
                    server_ref.transient_503_remaining -= 1
                    self._send_json(503, {"errors": ["transient leader failover"]})
                    return

                parsed = urllib.parse.urlsplit(self.path)
                path = urllib.parse.unquote(parsed.path)
                query = urllib.parse.parse_qs(parsed.query)

                if path == "/v1/auth/token/lookup-self":
                    meta = self._require_token()
                    if meta is None:
                        return
                    self._send_json(
                        200,
                        {
                            "data": {
                                "display_name": meta.get("display_name", f"oidc-{meta['user']}"),
                                "path": meta.get("path", "auth/oidc/oidc/callback"),
                                "meta": meta.get("token_meta", {"role": DEFAULT_OPENBAO_HUMAN_ROLE}),
                            }
                        },
                    )
                    return

                if path.startswith("/v1/secret/metadata/") and query.get("list") == ["true"]:
                    meta = self._require_token()
                    if meta is None:
                        return
                    prefix = path[len("/v1/secret/metadata/") :].strip("/")
                    if not self._authorized_for_subpath(meta, prefix, write=True):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    prefix_slash = f"{prefix}/"
                    children: set[str] = set()
                    for stored_path in server_ref.kv_data:
                        if not stored_path.startswith(prefix_slash):
                            continue
                        rest = stored_path[len(prefix_slash) :]
                        if "/" in rest:
                            children.add(rest.split("/", 1)[0] + "/")
                        elif rest:
                            children.add(rest)
                    if not children:
                        self._send_json(404, {"errors": []})
                        return
                    self._send_json(200, {"data": {"keys": sorted(children)}})
                    return

                if path.startswith("/v1/secret/data/"):
                    meta = self._require_token()
                    if meta is None:
                        return
                    subpath = path[len("/v1/secret/data/") :]
                    if not self._authorized_for_subpath(meta, subpath, write=False):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    stored = server_ref.kv_data.get(subpath)
                    if stored is None:
                        self._send_json(404, {"errors": []})
                        return
                    self._send_json(200, {"data": {"data": stored}})
                    return

                self._send_json(404, {"errors": ["not found"]})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def __enter__(self) -> "FakeOpenBaoServer":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)
