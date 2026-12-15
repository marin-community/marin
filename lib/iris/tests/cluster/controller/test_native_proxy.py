# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from urllib.parse import unquote, urlsplit

import httpx
import jwt
import pytest
import uvicorn
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from iris.cluster.config import (
    AuthConfig,
    IapAuthConfig,
    IrisClusterConfig,
    UserBudgetTier,
    resolve_config_secrets,
    resolve_principal_references,
)
from iris.cluster.controller import reads
from iris.cluster.controller.auth import (
    FINELOG_AUDIENCE,
    VERIFIED_IDENTITY_HEADER,
    NativeProxyAuthConfig,
    NativeProxyAuthMode,
    NativeProxyIdentityAuthenticator,
    create_controller_auth,
)
from iris.cluster.controller.budget import reconcile_user_budget_tiers
from iris.cluster.controller.db import ControllerDB
from iris.cluster.controller.endpoints import ProxyEndpointMapping, ProxyRegistrySnapshot
from iris.cluster.controller.native_proxy import PROXY_DECISION_PATH, NativeProxy
from iris.cluster.controller.native_proxy_metrics import NativeProxyTelemetry, flush_native_proxy_metrics
from iris.cluster.types import JobName
from iris.managed_thread import ThreadContainer
from iris.rpc import job_pb2
from rigging import telemetry
from rigging.server_auth import AuthRequest
from rigging.testing import RecordingTelemetryTransport, use_telemetry_transport
from rigging.timing import Duration, ExponentialBackoff, Timestamp
from rigging.token_authority import generate_ed25519_keypair
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Route

_ENDPOINT_NAME = "/system/native-test"
_ENCODED_NAME = "system.native-test"
_IAP_KEYS_PATH = "/iap-keys"


@pytest.fixture
def telemetry_transport(monkeypatch):
    telemetry.shutdown(0)
    transport = RecordingTelemetryTransport()
    use_telemetry_transport(monkeypatch, transport)
    yield transport
    telemetry.shutdown(1)


def _standalone_proxy(auth_config_json: str) -> NativeProxy:
    proxy = NativeProxy(
        "127.0.0.1",
        0,
        "http://127.0.0.1:9",
        "native-proxy-test",
        auth_config_json,
    )
    proxy.replace_registry(
        json.dumps(
            asdict(
                ProxyRegistrySnapshot(
                    generation=1,
                    endpoints=(
                        ProxyEndpointMapping(
                            endpoint_id="native-test",
                            name=_ENDPOINT_NAME,
                            address="http://127.0.0.1:9",
                            link_access=False,
                            peer_id=None,
                            task_id=None,
                            timeout_seconds=None,
                            lease_deadline_epoch_ms=None,
                        ),
                    ),
                )
            )
        )
    )
    return proxy


def _start_upstream(threads: ThreadContainer, iap_keys: dict[str, str] | None = None) -> tuple[str, list[bytes]]:
    received_bodies: list[bytes] = []

    async def echo(request: Request) -> JSONResponse:
        body = await request.body()
        received_bodies.append(body)
        return JSONResponse(
            {
                "body_bytes": len(body),
                "authorization": request.headers.get("authorization"),
                "cookie": request.headers.get("cookie"),
                "proxy_prefix": request.headers.get("x-forwarded-prefix"),
                "verified_identity": request.headers.get(VERIFIED_IDENTITY_HEADER),
                "decision_secret": request.headers.get("x-iris-decision-secret"),
                "iap_assertion": request.headers.get("x-goog-iap-jwt-assertion"),
                "session_id": request.headers.get("x-session-id"),
            },
            headers={"x-native-upstream": "reached"},
        )

    async def redirect(_request: Request) -> RedirectResponse:
        return RedirectResponse("/login", status_code=307)

    async def reject(_request: Request) -> JSONResponse:
        return JSONResponse({"detail": "upstream auth"}, status_code=401)

    async def public_keys(_request: Request) -> JSONResponse:
        return JSONResponse(iap_keys or {})

    server = uvicorn.Server(
        uvicorn.Config(
            Starlette(
                routes=[
                    Route("/echo", echo, methods=["GET", "POST"]),
                    Route("/redirect", redirect),
                    Route("/reject", reject),
                    Route(_IAP_KEYS_PATH, public_keys),
                ]
            ),
            host="127.0.0.1",
            port=0,
            log_level="error",
            log_config=None,
        )
    )
    threads.spawn_server(server, name="native-proxy-upstream")
    ExponentialBackoff(initial=0.01, maximum=0.1).wait_until(
        lambda: server.started,
        timeout=Duration.from_seconds(5),
    )
    assert server.servers
    port = server.servers[0].sockets[0].getsockname()[1]
    return f"http://127.0.0.1:{port}", received_bodies


def test_native_listener_preserves_public_routes_and_streams_to_endpoint(
    make_controller,
) -> None:
    threads = ThreadContainer()
    try:
        upstream, received_bodies = _start_upstream(threads)
        controller = make_controller(
            host="127.0.0.1",
            port=0,
            endpoints={_ENDPOINT_NAME: upstream},
        )
        controller.start()

        payload = b"native request body" * 4096
        with httpx.Client(base_url=controller.url, follow_redirects=False) as client:
            assert client.get("/health").status_code == 200
            assert client.get(PROXY_DECISION_PATH).status_code == 404
            redirect = client.get(f"/proxy/{_ENCODED_NAME}")
            response = client.post(
                f"/proxy/{_ENCODED_NAME}/echo",
                content=payload,
                headers={
                    "authorization": "Bearer browser-secret",
                    "cookie": "session=browser-secret",
                    "x-session-id": "conversation-123",
                },
            )
            controller_rpc = client.post("/iris.cluster.ControllerService/ListJobs", json={})

        assert redirect.status_code == 307
        assert redirect.headers["location"] == f"/proxy/{_ENCODED_NAME}/"
        assert response.status_code == 200
        assert controller_rpc.status_code == 200
        assert response.headers["x-native-upstream"] == "reached"
        assert response.json() == {
            "body_bytes": len(payload),
            "authorization": None,
            "cookie": None,
            "proxy_prefix": f"/proxy/{_ENCODED_NAME}",
            "verified_identity": None,
            "decision_secret": None,
            "iap_assertion": None,
            "session_id": "conversation-123",
        }
        assert received_bodies == [payload]
    finally:
        threads.stop()


def test_native_proxy_preserves_responses_across_sequential_and_concurrent_requests(make_controller) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"path": self.path}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args) -> None:
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    try:
        address = f"http://127.0.0.1:{upstream.server_port}"
        controller = make_controller(host="127.0.0.1", port=0, endpoints={_ENDPOINT_NAME: address})
        controller.start()

        route_prefix = f"/proxy/{_ENCODED_NAME}"
        sequential_paths = [f"/sequential/{index}" for index in range(4)]
        concurrent_paths = [f"/concurrent/{index}" for index in range(16)]
        with httpx.Client(base_url=controller.url, trust_env=False) as client:
            responses = [client.get(f"{route_prefix}{path}") for path in sequential_paths]
            with ThreadPoolExecutor(max_workers=8) as executor:
                burst = list(executor.map(client.get, (f"{route_prefix}{path}" for path in concurrent_paths)))

        assert [(response.status_code, response.json()) for response in responses] == [
            (200, {"path": path}) for path in sequential_paths
        ]
        assert [(response.status_code, response.json()) for response in burst] == [
            (200, {"path": path}) for path in concurrent_paths
        ]
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)


def test_controller_begin_shutdown_rejects_endpoint_discovery(make_controller) -> None:
    controller = make_controller(host="127.0.0.1", port=0)
    controller.start()

    with httpx.Client(base_url=controller.url, trust_env=False) as client:
        assert client.post("/iris.cluster.EndpointService/ListEndpoints", json={}).status_code == 200

        controller.begin_shutdown()

        endpoint_response = client.post("/iris.cluster.EndpointService/ListEndpoints", json={})
        health_response = client.get("/health")

    assert endpoint_response.status_code == 503
    assert endpoint_response.json()["code"] == "unavailable"
    assert health_response.status_code == 503
    assert health_response.json()["status"] == "unavailable"


def test_native_rpc_metrics_aggregate_controllers_in_one_process(make_controller, tmp_path, telemetry_transport) -> None:
    controllers = [
        make_controller(
            host="127.0.0.1",
            port=0,
            local_state_dir=tmp_path / name,
            remote_state_dir=f"file://{tmp_path}/{name}-remote",
        )
        for name in ("first", "second")
    ]
    for controller in controllers:
        controller.start()
        response = httpx.post(
            f"{controller.url}/iris.cluster.ControllerService/ListJobs",
            json={},
        )
        assert response.status_code == 200

    labels = {
        "service": "iris.cluster.ControllerService",
        "method": "ListJobs",
        "upstream": "controller",
    }

    flush_native_proxy_metrics()
    telemetry_transport.wait_for_value("rpc_requests_total", labels, 2)
    telemetry_transport.wait_for_value("rpc_responses_total", {**labels, "status": "200"}, 2)
    telemetry_transport.wait_for_value("rpc_in_flight", labels, 0)
    telemetry_transport.wait_for_value("rpc_duration_seconds_count", labels, 2)
    assert (
        telemetry_transport.record("rpc_requests_total", labels)["attributes"]["source_temporality"]
        == "cumulative_snapshot"
    )
    assert telemetry_transport.record("rpc_in_flight", labels)["attributes"]["source_temporality"] == "current_snapshot"


class _RecordingTelemetrySession:
    """Accept telemetry POSTs at the HTTP client boundary and keep their headers."""

    def __init__(self) -> None:
        self.headers: list[dict[str, str]] = []
        self.received = threading.Event()

    def post(self, endpoint: str, *, data: bytes, headers: dict[str, str], timeout: object) -> httpx.Response:
        del endpoint, data, timeout
        self.headers.append(headers)
        self.received.set()
        return httpx.Response(200, json={"batch_id": headers["Idempotency-Key"], "status": "accepted"})

    def close(self) -> None:
        pass


def test_controller_telemetry_sends_its_finelog_jwt(make_controller, monkeypatch) -> None:
    telemetry.shutdown(0)
    session = _RecordingTelemetrySession()
    monkeypatch.setattr(telemetry, "requests", SimpleNamespace(Session=lambda: session))
    keypair = generate_ed25519_keypair()
    auth = create_controller_auth(None, cluster_name="hub-test", signing_key_pem=keypair.private_pem)
    controller = make_controller(host="127.0.0.1", port=0, auth=auth, cluster_id="hub-test")
    try:
        controller.start()
        assert httpx.post(f"{controller.url}/iris.cluster.ControllerService/ListJobs", json={}).status_code == 200
        flush_native_proxy_metrics()

        assert session.received.wait(5)
        scheme, _, token = session.headers[0]["Authorization"].partition(" ")
        assert scheme == "Bearer"
        claims = jwt.decode(
            token,
            keypair.public_pem,
            algorithms=["EdDSA"],
            audience=FINELOG_AUDIENCE,
            issuer="hub-test",
        )
        assert claims["sub"] == "hub-test"
    finally:
        telemetry.shutdown(1)


def test_native_metrics_polling_recovers_after_initial_snapshot_failure(telemetry_transport) -> None:
    class TransientMetricsProxy:
        rpc_reads = 0

        @property
        def rpc_metrics_json(self) -> str:
            self.rpc_reads += 1
            if self.rpc_reads == 1:
                return "{"
            return json.dumps(
                {
                    "series": [
                        {
                            "service": "iris.test.Service",
                            "method": "Poll",
                            "upstream": "controller",
                            "requests": 7,
                            "responses": {},
                            "in_flight": 0,
                            "latency_buckets": [],
                            "latency_count": 0,
                            "latency_sum_seconds": 0.0,
                        }
                    ]
                }
            )

        @property
        def proxy_metrics_json(self) -> str:
            return json.dumps(
                {
                    "aggregate": {
                        "endpoint": "",
                        "method": "",
                        "route_kind": "",
                        "requests": 0,
                        "responses": {},
                        "in_flight": 0,
                        "latency_buckets": [],
                        "latency_count": 0,
                        "latency_sum_seconds": 0.0,
                        "request_bytes": 0,
                        "response_bytes": 0,
                    },
                    "series": [],
                }
            )

    telemetry.configure(endpoint="http://finelog/v1/telemetry", service="iris-controller")
    proxy = cast(NativeProxy, TransientMetricsProxy())
    publisher = NativeProxyTelemetry(interval=0.01)
    publisher.attach(proxy)
    try:
        labels = {"service": "iris.test.Service", "method": "Poll", "upstream": "controller"}
        telemetry_transport.wait_for_value(
            "rpc_requests_total",
            labels,
            7,
        )
        assert telemetry_transport.record("rpc_requests_total", labels)["value"] == 7
    finally:
        publisher.detach(proxy)


def test_native_metrics_concurrent_detach_and_reattach_publishes_new_proxy_snapshot(
    telemetry_transport,
) -> None:
    class BlockingMetricsProxy:
        def __init__(self) -> None:
            self.first_read_started = threading.Event()
            self.release_first_read = threading.Event()
            self.next_read_started = threading.Event()
            self.reads = 0

        @property
        def rpc_metrics_json(self) -> str:
            self.reads += 1
            if self.reads == 1:
                self.first_read_started.set()
                assert self.release_first_read.wait(1)
            else:
                self.next_read_started.set()
            return json.dumps(
                {
                    "series": [
                        {
                            "service": "iris.test.Service",
                            "method": "ConcurrentAttach",
                            "upstream": "controller",
                            "requests": self.reads,
                            "responses": {},
                            "in_flight": 0,
                            "latency_buckets": [],
                            "latency_count": 0,
                            "latency_sum_seconds": 0.0,
                        }
                    ]
                }
            )

        @property
        def proxy_metrics_json(self) -> str:
            return json.dumps(
                {
                    "aggregate": {
                        "endpoint": "",
                        "method": "",
                        "route_kind": "",
                        "requests": 0,
                        "responses": {},
                        "in_flight": 0,
                        "latency_buckets": [],
                        "latency_count": 0,
                        "latency_sum_seconds": 0.0,
                        "request_bytes": 0,
                        "response_bytes": 0,
                    },
                    "series": [],
                }
            )

    telemetry.configure(endpoint="http://finelog/v1/telemetry", service="iris-controller")
    fake = BlockingMetricsProxy()
    proxy = cast(NativeProxy, fake)
    publisher = NativeProxyTelemetry(interval=0.01)
    publisher.attach(proxy)
    assert fake.first_read_started.wait(1)

    detacher = threading.Thread(target=publisher.detach, args=(proxy,))
    detacher.start()
    fake.release_first_read.set()
    detacher.join(timeout=1)
    assert not detacher.is_alive()

    publisher.attach(proxy)
    try:
        assert fake.next_read_started.wait(1)
        telemetry_transport.wait_for_value(
            "rpc_requests_total",
            {"service": "iris.test.Service", "method": "ConcurrentAttach", "upstream": "controller"},
            2,
        )
    finally:
        publisher.detach(proxy)


def test_native_proxy_transport_metrics_count_forwarded_bytes(make_controller, telemetry_transport) -> None:
    """A forwarded endpoint request emits byte-exact `proxy_*` telemetry, while a
    controller RPC does not. This also pins the Rust snapshot JSON to the publisher's
    contract: a shape drift would raise when the publisher unpacks the snapshot."""
    threads = ThreadContainer()
    try:
        upstream, _ = _start_upstream(threads)
        controller = make_controller(
            host="127.0.0.1",
            port=0,
            endpoints={_ENDPOINT_NAME: upstream},
        )
        controller.start()

        payload = b"native request body" * 4096
        with httpx.Client(base_url=controller.url, follow_redirects=False) as client:
            response = client.post(f"/proxy/{_ENCODED_NAME}/echo", content=payload)
            # A controller RPC terminates at the controller; it is RPC load, not
            # proxied transport, so it must not appear in the proxy family.
            assert client.post("/iris.cluster.ControllerService/ListJobs", json={}).status_code == 200
        assert response.status_code == 200

        flush_native_proxy_metrics()
        total = {"scope": "total"}
        telemetry_transport.wait_for_value("proxy_requests_total", total, 1)
        telemetry_transport.wait_for_value("proxy_request_bytes_total", total, len(payload))
        with telemetry_transport.condition:
            assert telemetry_transport.condition.wait_for(
                lambda: any(
                    record["name"] == "proxy_response_bytes_total"
                    and record["value"] > 0
                    and record["attributes"].get("scope") == "total"
                    for record in telemetry_transport.records
                ),
                timeout=5,
            )
        telemetry_transport.wait_for_value("proxy_responses_total", {**total, "status": "200"}, 1)

        # The bounded per-endpoint breakdown attributes the same request to its
        # endpoint, and no ControllerService route leaks into the proxy family.
        endpoint = {"scope": "endpoint", "endpoint": _ENCODED_NAME, "method": "POST", "route_kind": "endpoint"}
        telemetry_transport.wait_for_value("proxy_requests_total", endpoint, 1)
        telemetry_transport.wait_for_value(
            "proxy_request_bytes_total",
            {"scope": "endpoint", "endpoint": _ENCODED_NAME, "method": "POST", "route_kind": "endpoint"},
            len(payload),
        )
    finally:
        threads.stop()


def test_native_listener_caches_verified_jwt(make_controller) -> None:
    threads = ThreadContainer()
    try:
        upstream, _ = _start_upstream(threads)
        auth = create_controller_auth(None, cluster_name="native-test")
        assert auth.jwt_manager is not None
        token = auth.jwt_manager.create_token("test-user", "user", "native-test", ttl_seconds=300)
        endpoint_token = auth.jwt_manager.create_endpoint_token(_ENDPOINT_NAME, "native-endpoint-test")
        controller = make_controller(
            host="127.0.0.1",
            port=0,
            endpoints={_ENDPOINT_NAME: upstream},
            auth=auth,
        )
        controller.start()

        with httpx.Client(base_url=controller.url, headers={"authorization": f"Bearer {token}"}) as client:
            assert client.get(f"/proxy/{_ENCODED_NAME}/echo").status_code == 200
            assert client.get(f"/proxy/{_ENCODED_NAME}/echo").status_code == 200
        with httpx.Client(
            base_url=controller.url,
            headers={"authorization": f"Bearer {endpoint_token}"},
        ) as client:
            assert client.get(f"/proxy/{_ENCODED_NAME}/echo").status_code == 403

        stats = controller.native_proxy_stats
        assert stats is not None
        assert stats.jwt_cache_misses == 2
        assert stats.jwt_cache_hits == 1
    finally:
        threads.stop()


def test_native_listener_preserves_direct_controller_auth_without_trusting_forwarded_request(
    make_controller,
) -> None:
    auth = create_controller_auth(
        AuthConfig(trusted_cidrs=["10.0.0.0/8"]),
        cluster_name="native-controller-auth-test",
    )
    controller = make_controller(
        host="127.0.0.1",
        port=0,
        auth=auth,
    )
    controller.start()
    assert auth.jwt_manager is not None
    token = auth.jwt_manager.create_token("alice", "user", "controller-handoff", ttl_seconds=60)

    auth_config = httpx.get(
        f"{controller.url}/auth/config",
        headers={"x-forwarded-for": "203.0.113.10"},
    )
    authenticated_auth_config = httpx.get(
        f"{controller.url}/auth/config",
        headers={
            "authorization": f"Bearer {token}",
            "x-forwarded-for": "203.0.113.10",
        },
    )
    direct = httpx.post(
        f"{controller.url}/iris.cluster.ControllerService/ListJobs",
        json={},
        headers={"content-type": "application/json"},
    )
    forwarded = httpx.post(
        f"{controller.url}/iris.cluster.ControllerService/ListJobs",
        json={},
        headers={
            "content-type": "application/json",
            "x-forwarded-for": "203.0.113.10",
        },
    )
    authenticated = httpx.post(
        f"{controller.url}/iris.cluster.ControllerService/ListJobs",
        json={},
        headers={
            "content-type": "application/json",
            "authorization": f"Bearer {token}",
            "x-forwarded-for": "203.0.113.10",
        },
    )
    spoofed = httpx.post(
        f"{controller.url}/iris.cluster.ControllerService/ListJobs",
        json={},
        headers={
            "content-type": "application/json",
            "x-forwarded-for": "203.0.113.10",
            VERIFIED_IDENTITY_HEADER: "%7B%22user_id%22%3A%22admin%22%2C%22role%22%3A%22admin%22%7D",
        },
    )

    assert auth_config.json()["authenticated"] is False
    assert authenticated_auth_config.json()["authenticated"] is True
    assert direct.status_code == 200
    assert forwarded.status_code == 401
    assert authenticated.status_code == 200
    assert spoofed.status_code == 401


def test_iap_principal_resolution_enforces_personal_batch_access(make_controller, monkeypatch, tmp_path: Path) -> None:
    key_id = "iap-test"
    key = ec.generate_private_key(ec.SECP256R1())
    public_key = (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    audience = "/projects/1/global/backendServices/2"
    collaborator = "collaborator@example.com"
    reference = "principal:human-999"
    monkeypatch.setenv("TEST_PRINCIPAL_DIRECTORY", json.dumps({"human-999": collaborator}))
    config = IrisClusterConfig(
        auth=AuthConfig(
            iap=IapAuthConfig(signed_header_audience=audience, unprovisioned_role="admin"),
            principal_directory="env:TEST_PRINCIPAL_DIRECTORY",
            admin_users=[reference],
            user_roles={reference: "user"},
        ),
        user_budgets=[UserBudgetTier(user_ids=[reference], budget_limit=0, max_band=job_pb2.PRIORITY_BAND_BATCH)],
    )
    resolved = resolve_principal_references(resolve_config_secrets(config))
    auth = create_controller_auth(
        resolved.auth,
        cluster_name="iap-role-test",
        signing_key_pem=generate_ed25519_keypair().private_pem,
    )

    def headers(email: str) -> dict[str, str]:
        assertion = jwt.encode(
            {"aud": audience, "iss": "https://cloud.google.com/iap", "exp": int(time.time()) + 60, "email": email},
            key,
            algorithm="ES256",
            headers={"kid": key_id},
        )
        return {"x-goog-iap-jwt-assertion": assertion, "x-forwarded-for": "203.0.113.10"}

    threads = ThreadContainer()
    try:
        upstream, _ = _start_upstream(threads, iap_keys={key_id: public_key})
        monkeypatch.setattr("iris.cluster.controller.controller.IAP_PUBLIC_KEYS_URL", f"{upstream}{_IAP_KEYS_PATH}")
        db = ControllerDB(db_dir=tmp_path / "db")
        reconcile_user_budget_tiers(db, resolved.user_budgets, Timestamp.now())
        controller = make_controller(host="127.0.0.1", port=0, auth=auth, db=db)
        controller.start()
        with httpx.Client(base_url=controller.url) as client:
            for email, expected_role, expected_status in [
                (collaborator, "user", 403),
                ("operator@example.com", "admin", 200),
            ]:
                request_headers = headers(email)
                identity = client.post(
                    "/iris.cluster.ControllerService/GetCurrentUser", json={}, headers=request_headers
                )
                assert identity.status_code == 200
                assert identity.json()["userId"] == email
                assert identity.json()["role"] == expected_role
                budget = client.post(
                    "/iris.cluster.ControllerService/SetUserBudget",
                    json={"user_id": "other@example.com", "budget_limit": 100, "max_band": "PRIORITY_BAND_BATCH"},
                    headers=request_headers,
                )
                assert budget.status_code == expected_status
            request_headers = headers(collaborator)
            personal_budget = client.post(
                "/iris.cluster.ControllerService/GetUserBudget", json={"userId": collaborator}, headers=request_headers
            )
            assert personal_budget.status_code == 200
            assert personal_budget.json().get("budgetLimit", "0") == "0"
            assert personal_budget.json()["maxBand"] == "PRIORITY_BAND_BATCH"
            for band, expected_status in [("PRIORITY_BAND_BATCH", 200), ("PRIORITY_BAND_INTERACTIVE", 403)]:
                job_id = f"/{collaborator}/{band.lower()}"
                launched = client.post(
                    "/iris.cluster.ControllerService/LaunchJob",
                    json={
                        "name": job_id,
                        "entrypoint": {"runCommand": {"argv": ["true"]}},
                        "replicas": 1,
                        "priorityBand": band,
                    },
                    headers=request_headers,
                )
                assert launched.status_code == expected_status
                if expected_status == 200:
                    status = client.post(
                        "/iris.cluster.ControllerService/GetJobStatus", json={"jobId": job_id}, headers=request_headers
                    )
                    assert status.status_code == 200
                    assert status.json()["job"]["jobId"] == job_id
                    with db.read_snapshot() as snapshot:
                        assert reads.get_job_submitting_user(snapshot, JobName.from_wire(job_id)) == collaborator
            assert config.auth.user_roles == {reference: "user"}
    finally:
        threads.stop()


@pytest.mark.parametrize(
    ("mint", "expected_identity"),
    [
        pytest.param(
            lambda jwt: jwt.create_token("alice", "user", "controller-handoff", ttl_seconds=60),
            {"user_id": "alice", "role": "user", "audience": None},
            id="user",
        ),
        pytest.param(
            lambda jwt: jwt.create_task_token(JobName.from_wire("/alice/train"), attempt_uid="attempt-7"),
            {"user_id": "alice", "role": "task", "audience": None, "job_id": "/alice/train", "attempt_uid": "attempt-7"},
            id="task",
        ),
    ],
)
def test_native_listener_stamps_controller_identity_and_strips_caller_credentials(mint, expected_identity) -> None:
    threads = ThreadContainer()
    try:
        upstream, _ = _start_upstream(threads)
        auth = create_controller_auth(None, cluster_name="native-controller-handoff")
        assert auth.jwt_manager is not None
        token = mint(auth.jwt_manager)
        issuers, jwks = auth.jwt_manager.native_proxy_verification_material()
        proxy = NativeProxy(
            "127.0.0.1",
            0,
            upstream,
            "controller-handoff-secret",
            json.dumps(
                asdict(
                    NativeProxyAuthConfig(
                        mode=NativeProxyAuthMode.ENFORCING,
                        issuers=issuers,
                        jwks=jwks,
                        leeway_seconds=0,
                        cache_capacity=16,
                        cache_ttl_seconds=60,
                        trusted_cidrs=(),
                    )
                )
            ),
        )

        response = httpx.get(
            f"{proxy.address}/echo",
            headers={
                "authorization": f"Bearer {token}",
                "cookie": "iris_session=caller-cookie",
                "x-goog-iap-jwt-assertion": "caller-assertion",
                VERIFIED_IDENTITY_HEADER: "caller-spoof",
                "x-iris-decision-secret": "caller-spoof",
                "x-forwarded-for": "203.0.113.10",
            },
        )

        assert response.status_code == 200
        payload = response.json()
        assert payload["authorization"] is None
        assert payload["cookie"] is None
        assert payload["iap_assertion"] is None
        assert payload["decision_secret"] == "controller-handoff-secret"
        assert json.loads(unquote(payload["verified_identity"])) == expected_identity
        stamped = NativeProxyIdentityAuthenticator().authenticate(
            AuthRequest(token=None, headers={VERIFIED_IDENTITY_HEADER: payload["verified_identity"]})
        )
        assert stamped.identity == auth.jwt_manager.verify(token)
        proxy.stop()
    finally:
        threads.stop()


def test_native_listener_owns_endpoint_access_policy() -> None:
    threads = ThreadContainer()
    try:
        upstream, _ = _start_upstream(threads)
        auth = create_controller_auth(None, cluster_name="native-access-test")
        assert auth.jwt_manager is not None
        issuers, jwks = auth.jwt_manager.native_proxy_verification_material()
        proxy = NativeProxy(
            "127.0.0.1",
            0,
            "http://127.0.0.1:9",
            "native-access-test",
            json.dumps(
                asdict(
                    NativeProxyAuthConfig(
                        mode=NativeProxyAuthMode.ENFORCING,
                        issuers=issuers,
                        jwks=jwks,
                        leeway_seconds=0,
                        cache_capacity=16,
                        cache_ttl_seconds=60,
                        trusted_cidrs=(),
                    )
                )
            ),
        )
        proxy.replace_registry(
            json.dumps(
                asdict(
                    ProxyRegistrySnapshot(
                        generation=1,
                        endpoints=(
                            ProxyEndpointMapping(
                                endpoint_id="native-access",
                                name=_ENDPOINT_NAME,
                                address=upstream,
                                link_access=True,
                                peer_id=None,
                                task_id=None,
                                timeout_seconds=None,
                                lease_deadline_epoch_ms=None,
                            ),
                        ),
                    )
                )
            )
        )
        matching = auth.jwt_manager.create_endpoint_token(_ENDPOINT_NAME, "matching")
        wrong = auth.jwt_manager.create_endpoint_token("/system/other", "wrong")
        full = auth.jwt_manager.create_token("alice", "user", "full", ttl_seconds=60)
        forwarded = {"x-forwarded-for": "203.0.113.1"}

        with httpx.Client(base_url=proxy.address) as client:
            assert client.get(f"/proxy/t/{matching}/{_ENCODED_NAME}/echo", headers=forwarded).status_code == 200
            assert (
                client.get(
                    f"/proxy/{_ENCODED_NAME}/echo",
                    headers={**forwarded, "authorization": f"Bearer {wrong}"},
                ).status_code
                == 403
            )
            assert (
                client.get(
                    f"/proxy/{_ENCODED_NAME}/echo",
                    headers={**forwarded, "authorization": f"Bearer {full}"},
                ).status_code
                == 200
            )
            assert client.get(f"/proxy/{_ENCODED_NAME}/echo", headers=forwarded).status_code == 401

        proxy.replace_registry(
            json.dumps(
                asdict(
                    ProxyRegistrySnapshot(
                        generation=2,
                        endpoints=(
                            ProxyEndpointMapping(
                                endpoint_id="native-access",
                                name=_ENDPOINT_NAME,
                                address=upstream,
                                link_access=False,
                                peer_id=None,
                                task_id=None,
                                timeout_seconds=None,
                                lease_deadline_epoch_ms=None,
                            ),
                        ),
                    )
                )
            )
        )
        response = httpx.get(
            f"{proxy.address}/proxy/{_ENCODED_NAME}/echo",
            headers={**forwarded, "authorization": f"Bearer {matching}"},
        )
        assert response.status_code == 403
        proxy.stop()
    finally:
        threads.stop()


def test_native_listener_handles_subdomains_and_response_safety(make_controller) -> None:
    threads = ThreadContainer()
    try:
        upstream, _ = _start_upstream(threads)
        auth = create_controller_auth(
            AuthConfig(trusted_cidrs=["10.0.0.0/8"]),
            cluster_name="native-loopback-test",
        )
        controller = make_controller(
            host="127.0.0.1",
            port=0,
            endpoints={_ENDPOINT_NAME: upstream},
            auth=auth,
        )
        controller.start()

        with httpx.Client(base_url=controller.url, follow_redirects=False) as client:
            subdomain = client.get(
                "/echo",
                headers={"host": f"{_ENCODED_NAME}.proxy.example.test"},
            )
            redirect = client.get(f"/proxy/{_ENCODED_NAME}/redirect")
            rejected = client.get(f"/proxy/{_ENCODED_NAME}/reject")

        assert subdomain.status_code == 200
        assert subdomain.json()["proxy_prefix"] is None
        assert redirect.status_code == 307
        assert redirect.headers["location"] == f"/proxy/{_ENCODED_NAME}/login"
        assert rejected.status_code == 502
    finally:
        threads.stop()


def test_native_listener_fails_closed_while_registry_is_paused(permissive_native_proxy_auth_json: str) -> None:
    with _standalone_proxy(permissive_native_proxy_auth_json) as proxy:
        proxy.pause_registry()

        response = httpx.get(f"{proxy.address}/proxy/{_ENCODED_NAME}/echo")

    assert response.status_code == 503


def _raw_http_request(
    base_url: str,
    method: str,
    raw_target: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, bytes]:
    """Send an HTTP/1.1 request without client-side RFC 3986 path normalization."""
    parsed = urlsplit(base_url)
    conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port, timeout=5)
    try:
        conn.request(method, raw_target, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def test_native_proxy_blocks_percent_encoded_paths_and_preserves_public_and_authed_routes(
    make_controller,
) -> None:
    """End-to-end check with the compiled NativeProxy fronting ControllerDashboard.

    Uses raw HTTP/1.1 requests so percent-encoded characters like ``%69`` reach
    the proxy verbatim rather than being normalized by httpx.
    """
    auth = create_controller_auth(
        AuthConfig(trusted_cidrs=["10.0.0.0/8"]),
        cluster_name="native-percent-encoding-test",
    )
    controller = make_controller(host="127.0.0.1", port=0, auth=auth)
    controller.start()
    assert auth.jwt_manager is not None
    token = auth.jwt_manager.create_token("alice", "user", "percent-encoding-test", ttl_seconds=60)

    forwarded_rpc_headers = {
        "Content-Type": "application/json",
        "X-Forwarded-For": "203.0.113.10",
    }

    # Unauthenticated percent-encoded RPC paths must fail closed with 401.
    for encoded_rpc in (
        "/%69ris.cluster.ControllerService/ListJobs",
        "/%69ris.cluster.ControllerService/GetCurrentUser",
        "/%69ris.cluster.EndpointService/ListEndpoints",
        "/iris.cluster.ControllerService%2fListJobs",
    ):
        status, _ = _raw_http_request(
            controller.url,
            "POST",
            encoded_rpc,
            headers=forwarded_rpc_headers,
            body=b"{}",
        )
        assert status == 401, f"expected 401 for {encoded_rpc}"

    # Percent-encoded internal proxy-decision paths must return 404 (never
    # reaching the controller's decision handler even on direct loopback).
    for encoded_decision in (
        PROXY_DECISION_PATH,
        "/%5firis/internal/proxy-decision",
        "/_iris%2finternal/proxy-decision",
        "/_iris/internal/proxy%2ddecision",
    ):
        status, _ = _raw_http_request(
            controller.url,
            "POST",
            encoded_decision,
            headers={"Content-Type": "application/json"},
            body=b"{}",
        )
        assert status == 404, f"expected 404 for {encoded_decision}"

    # Percent-encoded /proxy/ prefixes must be rejected with 400.
    for encoded_proxy in ("/%70roxy/system.native-test/echo", "/proxy%2fsystem.native-test/echo"):
        status, _ = _raw_http_request(
            controller.url,
            "GET",
            encoded_proxy,
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert status == 400, f"expected 400 for {encoded_proxy}"

    # Authenticated requests succeed on both literal and percent-encoded RPC
    # paths and carry the caller's verified identity (not anonymous admin).
    authed_headers = {**forwarded_rpc_headers, "Authorization": f"Bearer {token}"}
    for rpc_path in (
        "/iris.cluster.ControllerService/GetCurrentUser",
        "/%69ris.cluster.ControllerService/GetCurrentUser",
    ):
        status, body = _raw_http_request(
            controller.url,
            "POST",
            rpc_path,
            headers=authed_headers,
            body=b"{}",
        )
        assert status == 200
        payload = json.loads(body)
        assert payload["userId"] == "alice"
        assert payload["role"] == "user"

    # Public routes still succeed without credentials.
    forwarded = {"X-Forwarded-For": "203.0.113.10"}
    with httpx.Client(base_url=controller.url, trust_env=False) as client:
        assert client.get("/", headers=forwarded).status_code == 200
        assert client.get("/health", headers=forwarded).status_code == 200
        assert client.get("/.well-known/jwks.json", headers=forwarded).status_code == 200
        auth_cfg = client.get("/auth/config", headers=forwarded)
        assert auth_cfg.status_code == 200
        assert auth_cfg.json()["authenticated"] is False
        session = client.post(
            "/auth/session",
            json={"token": token},
            headers={
                **forwarded,
                "Origin": "https://iris.example.test",
                "X-Forwarded-Host": "iris.example.test",
                "X-Forwarded-Proto": "https",
            },
        )
        assert session.status_code == 200


def test_native_proxy_null_auth_stamps_explicit_anonymous_identity(make_controller) -> None:
    """With auth disabled, NativeProxy stamps an explicit anonymous identity that
    the fail-closed Python authenticator accepts."""
    controller = make_controller(host="127.0.0.1", port=0)
    controller.start()

    forwarded = {"X-Forwarded-For": "203.0.113.10"}
    with httpx.Client(base_url=controller.url, trust_env=False) as client:
        current = client.post("/iris.cluster.ControllerService/GetCurrentUser", json={}, headers=forwarded)
        auth_cfg = client.get("/auth/config", headers=forwarded)

    assert current.status_code == 200
    assert current.json()["userId"] == "anonymous"
    assert current.json()["role"] == "admin"
    assert auth_cfg.status_code == 200
    assert auth_cfg.json()["authenticated"] is True
