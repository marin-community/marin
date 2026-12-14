# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for live finelog, Iris, GitHub, and W&B bridge sources."""

import json
from datetime import UTC, datetime, timedelta

import finelog_source as finelog_source_mod
import httpx
import iris_source as iris_source_mod
import jwt
import pyarrow as pa
import pytest
from config import CloudflareAccessCredentials, ClusterTarget, Ed25519FinelogAuth, StaticFinelogAuth
from conftest import bridge_config
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from errors import FinelogUnavailableError, UpstreamError
from finelog.errors import StatsError
from finelog_health import FinelogRole
from finelog_source import FinelogSource
from github_source import GithubSource
from google.api_core.exceptions import Forbidden, ServiceUnavailable
from iris_source import IrisSource
from k8s_source import K8sFleet
from nightly_config import NIGHTLY_LANES
from server import create_app
from starlette.testclient import TestClient
from wandb_source import LoggedPoint, WandbSource

TARGET = ClusterTarget(name="marin", project="p", zone="z", instance_filter="f", controller_filter="c")
HEALTH_QUERY = 'SELECT * FROM "log" LIMIT 1'


def _iris(handler) -> IrisSource:
    source = IrisSource(TARGET, timeout=5.0)
    source._base_url = "http://controller:10000"  # skip GCE discovery
    source._client = httpx.Client(transport=httpx.MockTransport(handler), headers={"content-type": "application/json"})
    return source


def _github(handler) -> GithubSource:
    source = GithubSource(auth=None, timeout=5.0)
    source._client = httpx.Client(transport=httpx.MockTransport(handler), headers=source._client.headers)
    return source


def _wandb(handler) -> WandbSource:
    source = WandbSource(timeout=5.0)
    source._client = httpx.Client(transport=httpx.MockTransport(handler), headers=source._client.headers)
    return source


class _FakeLogClient:
    def __init__(self, raises: Exception | None = None) -> None:
        self._raises = raises

    def query(self, sql: str, *, max_rows: int) -> pa.Table:
        assert sql == HEALTH_QUERY
        assert max_rows == 1
        if self._raises is not None:
            raise self._raises
        return pa.table({"1": [1]})


def _finelog(raises: Exception | None = None) -> FinelogSource:
    source = FinelogSource(TARGET, timeout_ms=5_000)
    source._client = _FakeLogClient(raises)
    return source


def test_finelog_health_probes_the_log_query_path():
    row = _finelog().health()
    assert isinstance(row.latency_ms, int)
    assert (row.cluster, row.server, row.role) == ("marin", "finelog-marin", FinelogRole.HUB)
    assert row.responsive is True
    assert (row.ready, row.desired, row.error_class) == (1, 1, "")


def test_finelog_health_reports_query_failures_without_raising():
    row = _finelog(TimeoutError("slow")).health()
    assert (row.cluster, row.server, row.role) == ("marin", "finelog-marin", FinelogRole.HUB)
    assert row.responsive is False
    assert (row.ready, row.desired, row.latency_ms, row.error_class) == (0, 1, None, "TimeoutError")


def test_finelog_health_does_not_mask_programming_errors():
    with pytest.raises(ValueError, match="bug"):
        _finelog(ValueError("bug")).health()


def test_finelog_query_classifies_only_retryable_rpc_failures_as_unavailable():
    unavailable = StatsError("query failed")
    unavailable.__cause__ = ConnectError(Code.UNAVAILABLE, "down")
    with pytest.raises(FinelogUnavailableError):
        _finelog(unavailable).query(HEALTH_QUERY, max_rows=1)

    invalid = StatsError("invalid query")
    invalid.__cause__ = ConnectError(Code.INVALID_ARGUMENT, "syntax error")
    with pytest.raises(StatsError) as raised:
        _finelog(invalid).query(HEALTH_QUERY, max_rows=1)
    assert raised.value is invalid


def test_finelog_query_classifies_only_retryable_discovery_failures_as_unavailable():
    with pytest.raises(FinelogUnavailableError):
        _finelog(ServiceUnavailable("temporarily unavailable")).query(HEALTH_QUERY, max_rows=1)

    forbidden = Forbidden("permission denied")
    with pytest.raises(Forbidden) as raised:
        _finelog(forbidden).query(HEALTH_QUERY, max_rows=1)
    assert raised.value is forbidden


def test_finelog_relay_status_calls_connect_json_without_a_new_client_release():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://finelog:10001/finelog.stats.StatsService/ListRelayStatus"
        assert request.headers["connect-protocol-version"] == "1"
        assert request.read() == b"{}"
        return httpx.Response(
            200,
            json={
                "senders": [
                    {
                        "cluster": "cw-a",
                        "bootId": "boot",
                        "reportSequence": "1",
                        "target": "https://hub",
                        "receivedAtMs": "1000",
                        "namespaces": [],
                    }
                ]
            },
        )

    source = FinelogSource(TARGET, timeout_ms=5_000)
    source._relay_address = "http://finelog:10001"
    source._relay_http = httpx.Client(transport=httpx.MockTransport(handler))
    assert source.relay_status()[0].cluster == "cw-a"


def test_finelog_direct_url_skips_gce_discovery_and_sends_bearer_token(monkeypatch):
    monkeypatch.setattr(
        finelog_source_mod,
        "resolve_internal_ip",
        lambda *_args, **_kwargs: pytest.fail("GCE discovery should not run when finelog_url is set"),
    )
    direct = ClusterTarget(
        name="marin",
        project="p",
        zone="z",
        instance_filter="f",
        controller_filter="c",
        finelog_url="https://finelog.oa.dev/",
    )
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://finelog.oa.dev/finelog.stats.StatsService/ListRelayStatus"
        seen_auth.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"senders": []})

    source = FinelogSource(direct, timeout_ms=5_000, auth=StaticFinelogAuth("tok-123"))
    source._relay_http = httpx.Client(transport=httpx.MockTransport(handler))

    assert source._resolve_address("finelog-marin") == "https://finelog.oa.dev"
    assert source.relay_status() == ()
    assert seen_auth == ["Bearer tok-123"]

    # Verify the Connect interceptor on LogClient injects the same bearer header.
    class _FakeCtx:
        def __init__(self) -> None:
            self._headers: dict[str, str] = {}

        def request_headers(self) -> dict[str, str]:
            return self._headers

    ctx = _FakeCtx()
    (interceptor,) = source._client._interceptors
    interceptor.on_start_sync(ctx)
    assert ctx.request_headers()["authorization"] == "Bearer tok-123"


def test_finelog_ed25519_auth_mints_verifiable_jwt_and_rejects_bad_pem():
    private_key = Ed25519PrivateKey.generate()
    private_pem = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("utf-8")
    direct = ClusterTarget(
        name="marin",
        project="p",
        zone="z",
        instance_filter="f",
        controller_filter="c",
        finelog_url="https://finelog.oa.dev",
    )
    tokens: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        header = request.headers["authorization"]
        assert header.startswith("Bearer ")
        tokens.append(header.removeprefix("Bearer "))
        return httpx.Response(200, json={"senders": []})

    source = FinelogSource(direct, timeout_ms=5_000, auth=Ed25519FinelogAuth(private_pem, issuer="grafana"))
    source._relay_http = httpx.Client(transport=httpx.MockTransport(handler))
    source.relay_status()

    claims = jwt.decode(tokens[0], private_key.public_key(), algorithms=["EdDSA"], audience="finelog")
    assert claims["iss"] == "grafana"
    assert claims["sub"] == "grafana"
    assert claims["exp"] > claims["iat"]

    with pytest.raises(ValueError, match="FINELOG_SIGNING_KEY"):
        FinelogSource(direct, timeout_ms=5_000, auth=Ed25519FinelogAuth("not-a-pem"))


# --- IrisSource ------------------------------------------------------------


def test_job_counts_splits_inflight_from_terminal_and_names_states():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/ExecuteRawQuery")
        return httpx.Response(
            200,
            json={
                "columns": [{"name": "state", "type": "integer"}, {"name": "n", "type": "integer"}],
                "rows": ["[3, 5]", "[4, 10]", "[6, 2]", "[99, 1]"],
            },
        )

    assert _iris(handler).job_counts() == [
        {"bucket": "inflight", "state": "running", "count": 5},
        {"bucket": "last24h", "state": "succeeded", "count": 10},
        {"bucket": "last24h", "state": "killed", "count": 2},
        {"bucket": "last24h", "state": "state_99", "count": 1},
    ]


def test_workers_aggregates_healthy_only_per_region():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "hasMore": False,
                "workers": [
                    {
                        "healthy": True,
                        "metadata": {
                            "cpuCount": 4,
                            "memoryBytes": "100",
                            "device": {"tpu": {"count": 8}},
                            "attributes": {"region": {"stringValue": "us-east5"}},
                        },
                    },
                    {
                        "healthy": True,
                        "metadata": {"cpuCount": 2, "attributes": {"region": {"stringValue": "us-east5"}}},
                    },
                    {"healthy": False, "metadata": {"attributes": {"region": {"stringValue": "us-east5"}}}},
                    {"healthy": True, "metadata": {"cpuCount": 1}},  # no region -> unknown
                ],
            },
        )

    assert _iris(handler).workers() == [
        {"region": "unknown", "healthy": 1, "cpu_millicores": 1000, "memory_bytes": 0, "tpu_chips": 0},
        {"region": "us-east5", "healthy": 2, "cpu_millicores": 6000, "memory_bytes": 100, "tpu_chips": 8},
    ]


def test_workers_follows_pagination():
    pages = [
        {"hasMore": True, "workers": [{"healthy": True, "metadata": {"attributes": {"region": {"stringValue": "a"}}}}]},
        {
            "hasMore": False,
            "workers": [{"healthy": True, "metadata": {"attributes": {"region": {"stringValue": "b"}}}}],
        },
    ]
    seen_offsets = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_offsets.append(json.loads(request.content)["query"]["offset"])
        return httpx.Response(200, json=pages[len(seen_offsets) - 1])

    regions = {row["region"] for row in _iris(handler).workers()}
    assert regions == {"a", "b"}
    assert seen_offsets == [0, 1]


def test_health_reports_reachable_with_latency():
    result = _iris(lambda request: httpx.Response(200, json={})).health()
    assert result[0]["reachable"] is True
    assert result[0]["up"] == 1
    assert isinstance(result[0]["latency_ms"], int)


def test_health_reports_unreachable_without_raising():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    assert _iris(handler).health() == [{"reachable": False, "up": 0, "latency_ms": None, "error": "down"}]


def test_peers_reports_controller_heartbeat_reachability():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/ListPeers")
        return httpx.Response(
            200,
            json={
                "peers": [
                    {
                        "peerId": "cw-a",
                        "controllerAddress": "https://iris-cw-a.example",
                        "reachable": True,
                        "lastContactMs": "1",
                    },
                    {
                        "peerId": "cw-b",
                        "controllerAddress": "https://iris-cw-b.example",
                        "reachable": False,
                        "lastContactMs": "1",
                    },
                ]
            },
        )

    rows = _iris(handler).peers()
    assert [(row["peer"], row["state"], row["value"]) for row in rows] == [
        ("cw-a", "reachable", 0),
        ("cw-b", "unreachable", 1),
    ]
    assert all(row["last_contact_age_seconds"] > 0 for row in rows)


def test_controller_non_200_raises_upstream_error():
    with pytest.raises(UpstreamError) as excinfo:
        _iris(lambda request: httpx.Response(503)).job_counts()
    assert excinfo.value.source == "iris"
    assert excinfo.value.status_code == 502


def test_iris_direct_url_skips_gce_discovery_and_sends_cf_access_headers(monkeypatch):
    monkeypatch.setattr(
        iris_source_mod,
        "resolve_internal_ip",
        lambda *_args, **_kwargs: pytest.fail("GCE discovery should not run when iris_url is set"),
    )
    direct = ClusterTarget(
        name="marin",
        project="p",
        zone="z",
        instance_filter="f",
        controller_filter="c",
        iris_url="https://iris.oa.dev/",
    )
    seen: list[tuple[str, str | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            (
                str(request.url),
                request.headers.get("cf-access-client-id"),
                request.headers.get("cf-access-client-secret"),
            )
        )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"peers": []})

    source = IrisSource(
        direct,
        timeout=5.0,
        cf_access=CloudflareAccessCredentials("852955793d8c6ddb3704dde1aff513eb.access", "cf-secret"),
    )
    source._client = httpx.Client(transport=httpx.MockTransport(handler), headers=source._client.headers)

    assert source.peers() == []
    assert source.health()[0]["reachable"] is True
    assert seen == [
        (
            "https://iris.oa.dev/iris.cluster.ControllerService/ListPeers",
            "852955793d8c6ddb3704dde1aff513eb.access",
            "cf-secret",
        ),
        (
            "https://iris.oa.dev/health",
            "852955793d8c6ddb3704dde1aff513eb.access",
            "cf-secret",
        ),
    ]

    # Transport error on a static URL fails with 504 without falling back to GCE discovery.
    def fail_transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    source._client = httpx.Client(transport=httpx.MockTransport(fail_transport), headers=source._client.headers)
    with pytest.raises(UpstreamError) as excinfo:
        source.peers()
    assert excinfo.value.status_code == 504
    assert source.health()[0]["reachable"] is False


@pytest.mark.parametrize(
    ("cluster", "chip_type", "expected_percent"),
    [("cw-rno2a", "h100", 20.0), ("cw-us-east-02a", "h100", 20.0), ("cw-us-east-08a", "gb200", 45.0)],
)
def test_preemptible_capacity_counts_priority_bands_by_cluster(cluster, chip_type, expected_percent):
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    availability = {
        "version": 3,
        "observationEpochMs": str(now_ms),
        "amounts": {chip_type: "10"},
        "totalAmounts": {chip_type: "100"},
        "heldByBand": [
            {"band": "PRIORITY_BAND_BATCH", "amounts": {chip_type: "25"}},
            {"band": "PRIORITY_BAND_SCAVENGER", "amounts": {chip_type: "10"}},
            {"band": "PRIORITY_BAND_INTERACTIVE", "amounts": {chip_type: "55"}},
        ],
    }
    peers = [
        {
            "peerId": peer_id,
            "reachable": True,
            "backends": [{"kind": "kubernetes", "availability": snapshot}],
        }
        for peer_id, snapshot in [
            (cluster, availability),
            ("cw-stale", {**availability, "observationEpochMs": str(now_ms - 600_000)}),
        ]
    ]

    source = _iris(lambda request: httpx.Response(200, json={"peers": peers}))
    with _app(source) as client:
        response = client.get("/iris/marin/alerts/preemptible_capacity")

    assert response.status_code == 200
    assert response.json() == [
        {
            "cluster": cluster,
            "chip_type": chip_type,
            "idle": 10,
            "batch": 25,
            "scavenger": 10,
            "total": 100,
            "alert_capacity_percent": expected_percent,
        }
    ]


def test_preemptible_capacity_surfaces_unsupported_snapshot_schema():
    peer = {
        "peerId": "cw-new",
        "reachable": True,
        "backends": [
            {
                "kind": "kubernetes",
                "availability": {
                    "version": 4,
                    "observationEpochMs": str(int(datetime.now(UTC).timestamp() * 1000)),
                },
            }
        ],
    }
    source = _iris(lambda request: httpx.Response(200, json={"peers": [peer]}))
    with _app(source) as client:
        response = client.get("/iris/marin/alerts/preemptible_capacity")

    assert response.status_code == 502
    assert response.json()["source"] == "iris"


# --- GithubSource ----------------------------------------------------------


def _run(conclusion, status="completed", started="2026-07-17T03:00:00Z", updated="2026-07-17T03:05:00Z"):
    return {
        "id": 1,
        "run_attempt": 1,
        "conclusion": conclusion,
        "status": status,
        "head_sha": "abcdef1234567890",
        "run_started_at": started,
        "created_at": started,
        "updated_at": updated,
        "html_url": "https://x",
        "actor": {"login": "someone"},
    }


def test_ferries_shape_and_success_rate():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "/actions/workflows/" in request.url.path
        return httpx.Response(200, json={"workflow_runs": [_run("success"), _run("failure")]})

    rows = _github(handler).ferries()
    # 6 tiers across the 4 configured ferry groups, 2 runs each.
    assert len(rows) == 12
    first = rows[0]
    assert first["sha"] == "abcdef1" and first["duration_seconds"] == 300 and first["success_rate"] == 0.5
    assert first["group"] == "Canary ferry"


@pytest.mark.parametrize(("skip_step_conclusion", "state"), [("success", "skipped"), ("skipped", "run")])
def test_nightlies_mark_a_green_run_skipped_only_when_its_skip_step_ran(skip_step_conclusion, state):
    lane = next(lane for lane in NIGHTLY_LANES if lane.skip_step is not None)
    run_day = (datetime.now(UTC) - timedelta(days=1)).replace(
        hour=lane.hour, minute=lane.minute, second=0, microsecond=0
    )
    run = _run("success", started=run_day.isoformat(), updated=(run_day + timedelta(minutes=5)).isoformat())
    jobs_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/jobs"):
            jobs_requests.append(request.url.path)
            steps = [{"name": lane.skip_step, "conclusion": skip_step_conclusion}]
            return httpx.Response(200, json={"jobs": [{"steps": steps}]})
        if lane.workflow_file in request.url.path:
            return httpx.Response(200, json={"workflow_runs": [run]})
        return httpx.Response(200, json={"workflow_runs": []})

    source = _github(handler)
    source.nightlies()
    rows = source.nightlies()

    (cell,) = [row for row in rows if row["lane_id"] == lane.id and row["url"] == "https://x"]
    assert cell["state"] == state
    # A completed attempt never changes, so its jobs are read once; a re-run is a new attempt.
    assert len(jobs_requests) == 1
    run["run_attempt"] = 2
    source.nightlies()
    assert len(jobs_requests) == 2


def test_builds_maps_state_and_finalized_success_rate():
    nodes = [
        {
            "oid": "1",
            "abbreviatedOid": "1",
            "messageHeadline": "a",
            "committedDate": "2026-07-17T03:00:00Z",
            "url": "u",
            "author": {"user": {"login": "x"}},
            "statusCheckRollup": {"state": "SUCCESS"},
        },
        {
            "oid": "2",
            "abbreviatedOid": "2",
            "messageHeadline": "b",
            "committedDate": "2026-07-17T03:00:00Z",
            "url": "u",
            "author": {"user": {"login": "x"}},
            "statusCheckRollup": {"state": "FAILURE"},
        },
        {
            "oid": "3",
            "abbreviatedOid": "3",
            "messageHeadline": "c",
            "committedDate": "2026-07-17T03:00:00Z",
            "url": "u",
            "author": {"user": None, "name": "y"},
            "statusCheckRollup": None,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": {"repository": {"ref": {"target": {"history": {"nodes": nodes}}}}}})

    rows = _github(handler).builds()
    assert [r["state"] for r in rows] == ["SUCCESS", "FAILURE", "NONE"]
    assert rows[0]["success_rate"] == 0.5  # 1 success of 2 finalized (NONE excluded)
    assert rows[2]["author"] == "y"  # falls back to author.name when no user


def test_github_graphql_errors_raise():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"errors": [{"message": "bad"}]})

    with pytest.raises(UpstreamError) as excinfo:
        _github(handler).builds()
    assert excinfo.value.source == "github"


def test_wandb_points_follow_report_runset_and_drop_null_metric_rows():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "query Report" in body["query"]:
            spec = {"blocks": [{"type": "panel-grid", "metadata": {"runSets": [{"selections": {"tree": ["hero"]}}]}}]}
            return httpx.Response(
                200,
                json={"data": {"view": {"displayName": "Hero report", "spec": json.dumps(spec)}}},
            )
        spec = json.loads(body["variables"]["specs"][0])
        points = [
            {"_step": 99, "throughput/total_tokens": 10, "throughput/mfu": 0.42},
            {"_step": 100, "throughput/total_tokens": 20, "throughput/mfu": None},
            {"_step": 101, "throughput/total_tokens": 30, "throughput/mfu": 0.44},
        ]
        if "minStep" not in spec:
            points = points[:2]  # Whole-run sampling misses the child metric.
        points = [point for point in points if point["_step"] >= spec.get("minStep", 0)]
        run = {"branchPoint": {"step": 99}, "sampledHistory": [points]}
        return httpx.Response(200, json={"data": {"project": {"run": run}}})

    assert _wandb(handler).points("mfu") == [
        {
            "chart": "MFU (%)",
            "run": "hero",
            "tokens": tokens,
            "value": value,
            "report_title": "Hero report",
            "report_url": (
                "https://wandb.ai/marin-community/marin_moe/reports/"
                "535B-A23B-18T-Token-Hero-Run-Scaling-Ladder--VmlldzoxNzc2MDM5Ng"
            ),
        }
        for tokens, value in [(10, 0.42), (30, 0.44)]
    ]


def test_wandb_rejects_unknown_chart_without_network():
    with pytest.raises(ValueError, match="unknown W&B chart"):
        _wandb(lambda request: pytest.fail("unexpected request")).points("nope")


def _history_handler(found_in: str, points: list[dict], asked: list[tuple[str, list[str]]]):
    """Serve `points` from the project named `found_in`; record each project asked."""

    def handler(request: httpx.Request) -> httpx.Response:
        variables = json.loads(request.content)["variables"]
        asked.append((variables["project"], json.loads(variables["specs"][0])["keys"]))
        if variables["project"] != found_in:
            return httpx.Response(200, json={"data": {"project": None}})
        return httpx.Response(
            200,
            json={"data": {"project": {"run": {"state": "running", "sampledHistory": [points]}}}},
        )

    return handler


def test_wandb_run_history_searches_projects_and_drops_null_metric_rows():
    asked: list[tuple[str, list[str]]] = []
    points = [{"_step": 0, "train/loss": 3.1}, {"_step": 1, "train/loss": None}, {"_step": 2, "train/loss": 2.7}]

    rows = _wandb(_history_handler("marin", points, asked)).run_history("hero-run", metric="train/loss")

    # `_step` is the x axis because levanter logs through wandb.log(..., step=<step>).
    assert asked == [("marin_moe", ["_step", "train/loss"]), ("marin", ["_step", "train/loss"])]
    assert rows == [
        {
            "run": "hero-run",
            "project": "marin",
            "run_url": "https://wandb.ai/marin-community/marin/runs/hero-run",
            "step": step,
            "value": value,
        }
        for step, value in ((0, 3.1), (2, 2.7))
    ]


def test_wandb_run_history_pins_an_explicit_project_without_searching():
    asked: list[tuple[str, list[str]]] = []
    handler = _history_handler("marin_moe", [{"_step": 7, "train/loss": 2.5}], asked)

    rows = _wandb(handler).run_history("hero-run", metric="train/loss", project="marin_moe")

    assert [project for project, _ in asked] == ["marin_moe"]
    assert [row["step"] for row in rows] == [7]


def test_wandb_run_history_preserves_parent_and_samples_child_separately():
    parent = {"_step": 99, "train/loss": 1.25}
    child = [{"_step": 100, "train/loss": 1.20}, {"_step": 101, "train/loss": 1.22}]

    def handler(request: httpx.Request) -> httpx.Response:
        spec = json.loads(json.loads(request.content)["variables"]["specs"][0])
        # Whole-run sampling loses the first child point; the bounded query recovers it.
        points = [parent, child[-1]] if "minStep" not in spec else [parent, *child]
        points = [point for point in points if point["_step"] >= spec.get("minStep", 0)]
        run = {"branchPoint": {"step": 99}, "sampledHistory": [points]}
        return httpx.Response(200, json={"data": {"project": {"run": run}}})

    rows = _wandb(handler).run_history("fork", metric="train/loss", project="marin_moe")

    assert [(row["step"], row["value"]) for row in rows] == [(99, 1.25), (100, 1.20), (101, 1.22)]


def test_wandb_recent_points_carry_a_forks_parent_history_and_skip_an_absent_run():
    key = "eval_dropless/paloma/macro_loss"
    parent = [{"_step": step, "_timestamp": step * 10.0, key: loss} for step, loss in ((137_999, 2.20), (143_999, 2.19))]
    child = [{"_step": 146_999, "_timestamp": 1_469_990.0, key: 2.26}]

    def handler(request: httpx.Request) -> httpx.Response:
        variables = json.loads(request.content)["variables"]
        if variables["run"] != "fork":
            return httpx.Response(200, json={"data": {"project": {"run": None}}})
        spec = json.loads(variables["specs"][0])
        points = [point for point in parent + child if point["_step"] >= spec.get("minStep", 0)]
        run = {"branchPoint": {"step": 146_138}, "sampledHistory": [points]}
        return httpx.Response(200, json={"data": {"project": {"run": run}}})

    source = _wandb(handler)

    assert source.recent_points("fork", metric=key, count=2) == [
        LoggedPoint(step=143_999, value=2.19, timestamp=1_439_990.0),
        LoggedPoint(step=146_999, value=2.26, timestamp=1_469_990.0),
    ]
    assert source.recent_points("smoke-test", metric=key, count=2) == []


def _activity_handler(
    found_in: str, run: dict, asked: list[str], tps_points: list[dict] = (), history_reads: list[int] | None = None
):
    """Serve `run` for the activity query and `tps_points` for its history read.

    Only the activity search is recorded in `asked`; the history read that follows it
    asks the project the run was already found in, so it carries no new routing
    information. `history_reads` records the number of specs in each history read.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        variables = json.loads(request.content)["variables"]
        if "specs" in variables:  # the history read, not the activity search
            if variables["project"] != found_in:
                return httpx.Response(200, json={"data": {"project": None}})
            if history_reads is not None:
                history_reads.append(len(variables["specs"]))
            specs = [json.loads(spec) for spec in variables["specs"]]
            sampled = [[point for point in tps_points if point["_step"] >= spec.get("minStep", 0)] for spec in specs]
            history = {"state": "running", "sampledHistory": sampled}
            return httpx.Response(200, json={"data": {"project": {"run": history}}})
        asked.append(variables["project"])
        if variables["project"] != found_in:
            return httpx.Response(200, json={"data": {"project": None}})
        return httpx.Response(200, json={"data": {"project": {"run": run}}})

    return handler


def test_wandb_run_activity_separates_active_time_from_downtime():
    # `_runtime` is W&B's own count of the seconds a process was alive, restored at each
    # resume, so it is the run's active time across restarts and never includes the wait
    # between two attempts. Wall clock here is four days, of which ninety hours ran.
    # Progress efficiency divides the tokens this run produced by the mean rate times wall.
    # The reference rate is the mean over the history (2.5M here), not the summary's last
    # step, so a checkpoint step logging a low rate cannot skew it. This run is a fresh id
    # resumed at step 39,000 with a 10M-token batch, so total_tokens is 10M*(step+1): the
    # inherited count before its first step is reconstructed as 390.01e9 * 39000/39001, i.e.
    # 390e9, not the earliest sample's 390.01e9 (which would drop that first batch too).
    # Crediting the full 1038e9 over four days would read 120%; only 1038e9 - 390e9 counts,
    # and 648e9 / (2.5e6 * 345600) is 0.75.
    asked: list[str] = []
    run = {
        "state": "running",
        "createdAt": "2026-08-20T02:00:00Z",
        "heartbeatAt": "2026-08-24T02:00:00Z",
        "summaryMetrics": json.dumps({"_runtime": 90 * 3_600, "throughput/total_tokens": 1_038_000_000_000}),
    }
    tps_points = [
        {
            "_step": 39_000,
            "_timestamp": 1_787_364_000,
            "throughput/total_tokens": 390_010_000_000,
            "throughput/tokens_per_second": 2_000_000,
        },
        {
            "_step": 78_001,
            "_timestamp": 1_787_700_000,
            "throughput/total_tokens": 780_020_000_000,
            "throughput/tokens_per_second": 3_000_000,
        },
    ]

    (row,) = _wandb(_activity_handler("marin_moe", run, asked, tps_points)).run_activity("hero-run")

    assert asked == ["marin_moe"]
    assert row == {
        "run": "hero-run",
        "project": "marin_moe",
        "run_url": "https://wandb.ai/marin-community/marin_moe/runs/hero-run",
        "state": "running",
        "active_seconds": 324_000.0,
        "wall_seconds": 345_600.0,
        "downtime_seconds": 21_600.0,
        "active_share": 0.9375,
        "reference_tps": 2_500_000.0,
        "progress_efficiency": pytest.approx(0.75),
        "projected_finish_ms": None,  # no `_step` or `run_progress` in this summary
    }


@pytest.mark.parametrize("has_child_history", [False, True])
def test_wandb_run_activity_excludes_inherited_fork_history(has_child_history):
    created = datetime(2026, 9, 18, tzinfo=UTC)
    heartbeat = created + timedelta(seconds=200)
    run = {
        "state": "running",
        "createdAt": created.isoformat(),
        "heartbeatAt": heartbeat.isoformat(),
        "branchPoint": {"step": 99},
        "summaryMetrics": json.dumps(
            {
                "_step": 109 if has_child_history else 99,
                "run_progress": 0.545 if has_child_history else 0.495,
                "throughput/total_tokens": 110_000 if has_child_history else 100_000,
            }
        ),
    }
    points = [
        {
            "_step": step,
            "_timestamp": created.timestamp() + elapsed,
            "run_progress": step / 200,
            "throughput/total_tokens": tokens,
            "throughput/tokens_per_second": tps,
        }
        for step, elapsed, tokens, tps in [(99, -1000, 100_000, 1000), (100, 20, 101_000, 100), (109, 200, 110_000, 100)]
        if has_child_history or step == 99
    ]

    (row,) = _wandb(_activity_handler("marin_moe", run, [], points)).run_activity("fork")

    if has_child_history:
        # Only the child's 10,000 tokens count over its 200-second lifetime.
        assert row["reference_tps"] == 100
        assert row["progress_efficiency"] == pytest.approx(0.5)
        # Nine steps in 180 seconds: 91 remaining steps take another 1820 seconds.
        assert row["projected_finish_ms"] == round((heartbeat.timestamp() + 1820) * 1000)
    else:
        assert row["reference_tps"] is None
        assert row["progress_efficiency"] is None
        assert row["projected_finish_ms"] is None


def test_wandb_run_activity_credits_a_from_scratch_run_its_first_step():
    # A run started from step 0 inherited nothing, so its baseline reconstructs to zero and
    # its first step counts: total_tokens * 0 / 1 == 0. Without the reconstruction the first
    # sample would be taken as the baseline and a one-step run would report null. Here the
    # run has produced 100e9 tokens over a 100000s wall clock at a 2M reference rate, so
    # progress efficiency is 100e9 / (2e6 * 100000), i.e. 0.5.
    asked: list[str] = []
    run = {
        "state": "running",
        "createdAt": "2026-08-20T02:00:00Z",
        "heartbeatAt": "2026-08-21T05:46:40Z",
        "summaryMetrics": json.dumps({"_runtime": 90_000, "throughput/total_tokens": 100_000_000_000}),
    }
    tps_points = [
        {
            "_step": 0,
            "_timestamp": 1_787_364_000,
            "throughput/total_tokens": 100_000_000_000,
            "throughput/tokens_per_second": 2_000_000,
        }
    ]

    (row,) = _wandb(_activity_handler("marin_moe", run, asked, tps_points)).run_activity("hero-run")

    assert row["wall_seconds"] == 100_000.0
    assert row["reference_tps"] == 2_000_000.0
    assert row["progress_efficiency"] == pytest.approx(0.5)


def test_wandb_run_activity_reports_no_active_time_before_the_first_log():
    # A run that has been created but has logged nothing has no `_runtime` to read. The
    # tile then shows no data, which is true, rather than zero, which reads as a stall.
    # With no token rate and no tokens seen, progress efficiency is null for the same reason.
    asked: list[str] = []
    run = {
        "state": "running",
        "createdAt": "2026-08-20T02:00:00Z",
        "heartbeatAt": "2026-08-20T02:10:00Z",
        "summaryMetrics": "{}",
    }

    (row,) = _wandb(_activity_handler("marin", run, asked)).run_activity("hero-run")

    assert asked == ["marin_moe", "marin"]
    assert (row["active_seconds"], row["downtime_seconds"], row["active_share"]) == (None, None, None)
    assert row["wall_seconds"] == 600.0
    assert (row["reference_tps"], row["progress_efficiency"], row["projected_finish_ms"]) == (None, None, None)


def _projection_run(state: str, heartbeat: datetime) -> dict:
    return {
        "state": state,
        "createdAt": "2026-09-09T16:00:00Z",
        "heartbeatAt": heartbeat.isoformat(),
        "summaryMetrics": json.dumps(
            {"_runtime": 86_000, "_step": 85_320, "run_progress": 85_320 / 390_000, "throughput/total_tokens": 1.0}
        ),
    }


def test_wandb_run_activity_projects_the_finish_from_the_recent_step_rate():
    # A completion date extrapolates the step rate over the last 1,000 steps, between the
    # first and last logged points in that window, to the stop step that the last point's
    # `_step / run_progress` recovers. This run is a fresh id resumed at step 81,000. A
    # six-hour outage early on means its whole-life rate is 25 s a step (4,320 steps in 30
    # hours); its last 1,000 steps took 20 s each. With 304,680 steps to go on a
    # 390,000-step schedule, the recent rate puts the finish 70.5 days out. The whole-life
    # rate would add another 17.6 days for an outage the run has trained past.
    last_step_at = datetime(2026, 9, 10, 22, 30, tzinfo=UTC)
    # The process has been alive but silent for 100 minutes since its last step. The
    # heartbeat moves on while no step is logged, so it must not enter the rate.
    heartbeat = last_step_at + timedelta(minutes=100)
    points = [
        {
            "_step": step,
            "_timestamp": (last_step_at - timedelta(seconds=before)).timestamp(),
            "run_progress": step / 390_000,
            "throughput/total_tokens": 1.0,
            "throughput/tokens_per_second": 1.0,
        }
        for step, before in [(81_000, 30 * 3_600), (84_320, 1_000 * 20), (85_320, 0)]
    ]
    history_reads: list[int] = []

    handler = _activity_handler("marin_moe", _projection_run("running", heartbeat), [], points, history_reads)
    (row,) = _wandb(handler).run_activity("hero-run")

    projected = datetime.fromtimestamp(row["projected_finish_ms"] / 1000, UTC)
    assert projected == last_step_at + timedelta(seconds=304_680 * 20)
    assert projected == datetime(2026, 11, 20, 11, 10, tzinfo=UTC)
    # The token baseline and the rate window share one history request.
    assert history_reads == [2]

    # A window holding a single logged step has no rate, and so no date.
    (row,) = _wandb(_activity_handler("marin_moe", _projection_run("running", heartbeat), [], points[-1:])).run_activity(
        "hero-run"
    )
    assert row["projected_finish_ms"] is None


def test_wandb_run_activity_projects_no_finish_for_a_run_that_stopped():
    # A crashed run a fork replaced will never reach its stop step.
    heartbeat = datetime(2026, 9, 10, 22, 30, tzinfo=UTC)
    points = [
        {
            "_step": step,
            "_timestamp": (heartbeat - timedelta(seconds=(85_320 - step) * 20)).timestamp(),
            "run_progress": step / 390_000,
            "throughput/total_tokens": 1.0,
            "throughput/tokens_per_second": 1.0,
        }
        for step in (84_320, 85_320)
    ]

    (row,) = _wandb(_activity_handler("marin_moe", _projection_run("crashed", heartbeat), [], points)).run_activity(
        "hero-run"
    )

    assert row["projected_finish_ms"] is None


def test_wandb_run_activity_fails_loud_when_no_project_has_the_run():
    asked: list[str] = []

    with pytest.raises(UpstreamError) as excinfo:
        _wandb(_activity_handler("nowhere", {}, asked)).run_activity("hero-run")

    assert excinfo.value.status_code == 404
    assert asked == ["marin_moe", "marin"]


def test_wandb_run_history_fails_loud_when_no_project_has_the_run():
    asked: list[tuple[str, list[str]]] = []
    handler = _history_handler("nowhere", [], asked)

    with pytest.raises(UpstreamError) as excinfo:
        _wandb(handler).run_history("hero-run", metric="train/loss")

    assert excinfo.value.source == "wandb"
    assert excinfo.value.status_code == 404
    assert [project for project, _ in asked] == ["marin_moe", "marin"]


# --- endpoint routing / fail-loud ------------------------------------------


class _FakeIris:
    def __init__(self, target, *, raises=None, rows=None):
        self._target = target
        self._raises = raises
        self._rows = rows or []

    @property
    def target(self):
        return self._target

    def job_counts(self):
        if self._raises:
            raise self._raises
        return self._rows

    def peers(self):
        if self._raises:
            raise self._raises
        return self._rows


def _app(iris_source, github_source: GithubSource | None = None) -> TestClient:
    github = github_source or GithubSource(auth=None, timeout=5.0)
    return TestClient(
        create_app(bridge_config(), {}, {"marin": iris_source}, github, K8sFleet(()), WandbSource(timeout=5.0))
    )


def test_iris_endpoint_returns_rows():
    client = _app(_FakeIris(TARGET, rows=[{"bucket": "inflight", "state": "running", "count": 3}]))
    assert client.get("/iris/marin/job_counts").json() == [{"bucket": "inflight", "state": "running", "count": 3}]


def test_iris_peers_endpoint_returns_heartbeat_rows():
    rows = [{"peer": "cw-a", "state": "unreachable", "value": 1}]
    assert _app(_FakeIris(TARGET, rows=rows)).get("/iris/marin/peers").json() == rows


def test_dead_controller_fails_loud_not_empty():
    client = _app(_FakeIris(TARGET, raises=UpstreamError("iris", "controller unreachable", status_code=504)))
    resp = client.get("/iris/marin/job_counts")
    assert resp.status_code == 504
    assert resp.json()["source"] == "iris"


def test_unknown_cluster_on_iris_route_is_400():
    assert _app(_FakeIris(TARGET)).get("/iris/nope/job_counts").status_code == 400


def test_nightlies_endpoint_returns_linked_long_cells():
    run_day = (datetime.now(UTC) - timedelta(days=1)).replace(hour=6, minute=5, second=0, microsecond=0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "workflow_runs": [
                    {
                        "id": 1,
                        "run_attempt": 1,
                        "status": "completed",
                        "conclusion": "success",
                        "head_sha": "abcdef1234567890",
                        "created_at": run_day.isoformat(),
                        "run_started_at": run_day.isoformat(),
                        "updated_at": run_day.replace(hour=7, minute=30).isoformat(),
                        "html_url": "https://x",
                        "event": "schedule",
                    }
                ]
            },
        )

    rows = _app(_FakeIris(TARGET), github_source=_github(handler)).get("/github/nightlies").json()
    assert len(rows) == 7 * len(NIGHTLY_LANES)
    lane_ids = {lane.id for lane in NIGHTLY_LANES}
    assert {row["lane_id"] for row in rows} == lane_ids
    assert all("workflow_url" in row and "lane_order" in row for row in rows)
    assert any(row["url"] == "https://x" for row in rows)
