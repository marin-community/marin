# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests over the provisioning tree: the alerting YAML parses with resolvable
datasource UIDs and refIds, every rule's query URL answers on the bridge, and
dashboard datasources exist. These files only otherwise fail inside a deployed
Grafana, which is the most expensive place to find out."""

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import duckdb
import httpx
import pyarrow as pa
import pytest
import yaml
from config import CLUSTERS, K8S_CLUSTERS, ClusterTarget
from conftest import bridge_config, healthy_k8s_routes, k8s_api, make_k8s_source
from dashboard_stitch import stitch_all
from errors import FinelogUnavailableError
from finelog_health import FinelogHealth, FinelogRole
from github_source import GithubSource
from k8s_source import K8sFleet
from relay_health import RelaySenderStatus
from server import create_app
from starlette.testclient import TestClient
from training_observability import training_overview_dataset
from wandb_source import WandbSource

ROOT = Path(__file__).resolve().parent.parent
ALERTING = ROOT / "provisioning" / "alerting"
DASHBOARDS = ROOT / "dashboards"

EXPRESSION_UID = "__expr__"
# Grafana's built-in fan-out datasource: the panel's targets each name a real one.
MIXED_DATASOURCE = "-- Mixed --"
VALID_SEVERITIES = {"critical", "warning"}
CHECKPOINT_ALERT_UID = "iris-controller-checkpoint-failed"
CHECKPOINT_METRIC = "iris_controller_checkpoint_upload_success"


def _stitched_dashboards() -> dict[str, dict]:
    """Every dashboard as Grafana actually renders it: panelRef markers resolved.

    The checks below assert on the deployed shape, not the templated source —
    a panel's real datasource/columns/thresholds live in its fragment file once
    it's been extracted behind a panelRef.
    """
    return stitch_all(DASHBOARDS, DASHBOARDS / "panels")


def _all_panels(dashboard: dict) -> list[dict]:
    """Every panel including those nested inside collapsed rows."""
    return [nested for panel in dashboard["panels"] for nested in (panel, *panel.get("panels", []))]


def _target_sql(target: dict) -> list[str]:
    """The SQL an Infinity target sends in its `sql` URL parameter."""
    return [param["value"] for param in target.get("url_options", {}).get("params", []) if param["key"] == "sql"]


def _panel_sql(dashboard: dict) -> list[str]:
    """Every SQL string a dashboard sends, panels and template variables alike."""
    queries = [target for panel in _all_panels(dashboard) for target in panel.get("targets", [])]
    for variable in dashboard.get("templating", {}).get("list", []):
        query = variable.get("query")
        if isinstance(query, dict) and query.get("queryType") == "infinity":
            queries.append(query["infinityQuery"])
    return [sql for query in queries for sql in _target_sql(query)]


def _create_levanter_stream_view(database: duckdb.DuckDBPyConnection) -> None:
    database.execute('CREATE VIEW "levanter.metrics" AS SELECT * FROM telemetry_v1')


def _storage_usage_database() -> duckdb.DuckDBPyConnection:
    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE "storage.usage"(
            provider VARCHAR,
            metric VARCHAR,
            zone VARCHAR,
            bucket VARCHAR,
            storage_class VARCHAR,
            value_bytes DOUBLE,
            observed_at TIMESTAMPTZ,
            collected_at TIMESTAMPTZ,
            seq BIGINT
        )
        """
    )
    return database


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _datasources() -> dict[str, str]:
    """Provisioned datasource uid -> bridge base path (from its loopback URL)."""
    uids = {}
    for path in (ROOT / "provisioning" / "datasources").glob("*.yaml"):
        for datasource in _load(path)["datasources"]:
            uids[datasource["uid"]] = urlsplit(datasource["url"]).path
    return uids


def _rules() -> list[dict]:
    return [rule for group in _load(ALERTING / "rules.yaml")["groups"] for rule in group["rules"]]


def _route_for(rule: dict) -> dict:
    """The first notification-policy route whose matchers all hold for this rule's labels."""
    (policy,) = _load(ALERTING / "policies.yaml")["policies"]
    return next(
        route
        for route in policy["routes"]
        if all(
            operator == "=" and rule["labels"].get(label) == value for label, operator, value in route["object_matchers"]
        )
    )


def test_alert_rules_have_resolvable_datasources_and_refids():
    datasource_uids = set(_datasources())
    for rule in _rules():
        ref_ids = [node["refId"] for node in rule["data"]]
        assert len(ref_ids) == len(set(ref_ids)), f"{rule['uid']}: duplicate refIds"
        assert rule["condition"] in ref_ids, f"{rule['uid']}: condition points at a missing refId"
        for node in rule["data"]:
            assert node["model"]["refId"] == node["refId"], f"{rule['uid']}: model refId mismatch"
            uid = node["datasourceUid"]
            assert uid == EXPRESSION_UID or uid in datasource_uids, f"{rule['uid']}: unknown datasource {uid!r}"


def test_alert_rules_define_nodata_and_error_behavior():
    # Most alert endpoints return explicit zeros when healthy.
    for rule in _rules():
        no_data_ok = rule["uid"].startswith("coreweave-storage-") or rule["uid"] in {
            "node-runtime-filesystem-full",
            CHECKPOINT_ALERT_UID,
        }
        expected_no_data = "OK" if no_data_ok else "Alerting"
        assert rule["noDataState"] == expected_no_data, rule["uid"]
        expected_error = "KeepLast" if rule["labels"].get("notification") == "storage-daily" else "Alerting"
        assert rule["execErrState"] == expected_error, rule["uid"]
        assert rule["labels"]["severity"] in VALID_SEVERITIES, rule["uid"]


class _FakeIris:
    def __init__(self, name: str) -> None:
        self.target = ClusterTarget(name=name, project="p", zone="z", instance_filter="f", controller_filter="c")

    def health(self) -> list[dict]:
        return [{"reachable": True, "up": 1, "latency_ms": 3}]

    def peers(self) -> list[dict]:
        return [
            {
                "peer": "cw-a",
                "controller_address": "https://iris-cw-a.example",
                "state": "reachable",
                "last_contact_age_seconds": 3,
                "value": 0,
            }
        ]


class _FakeFinelog:
    def __init__(self, name: str) -> None:
        self.target = ClusterTarget(name=name, project="p", zone="z", instance_filter="f", controller_filter="c")

    def health(self) -> FinelogHealth:
        return FinelogHealth(
            cluster=self.target.name,
            server=f"finelog-{self.target.name}",
            role=FinelogRole.HUB,
            responsive=True,
            ready=1,
            desired=1,
            latency_ms=3,
            error_class="",
            error="",
        )

    def query(self, sql: str, *, max_rows: int) -> pa.Table:
        if CHECKPOINT_METRIC in sql:
            return pa.table({"cluster": ["cw-rno2a"], "value": [0]})
        if "node_filesystem_available_bytes" in sql:
            return pa.table(
                {"cluster": ["cw-a"], "node": ["n1"], "node_uid": ["uid1"], "mountpoint": ["/"], "value": [0.5]}
            )
        if '"storage.usage"' in sql:
            return pa.table(
                {
                    "region": ["US-EAST-02A"],
                    "storage_class": ["STANDARD"],
                    "current_value": [0.81],
                    "value": [0.81],
                    "forecast_72h": [0.81],
                }
            )
        return pa.table({})

    def relay_status(self) -> tuple[RelaySenderStatus, ...]:
        return ()


class _UnavailableFinelog(_FakeFinelog):
    def query(self, sql: str, *, max_rows: int) -> pa.Table:
        raise FinelogUnavailableError("unavailable")


def _bridge_client(finelog_source: _FakeFinelog) -> TestClient:
    iris_sources = {name: _FakeIris(name) for name in ("marin", "marin-dev")}
    fleet = K8sFleet([make_k8s_source(k8s_api(healthy_k8s_routes()))])
    return TestClient(
        create_app(
            bridge_config(),
            {"marin": finelog_source},
            iris_sources,
            GithubSource(auth=None, timeout=5.0),
            fleet,
            WandbSource(timeout=5.0),
        )
    )


def test_every_rule_query_url_answers_on_the_bridge():
    """Join each rule's datasource base path with its query URL and GET it for real."""
    client = _bridge_client(_FakeFinelog("marin"))
    base_paths = _datasources()
    for rule in _rules():
        for node in rule["data"]:
            if node["datasourceUid"] == EXPRESSION_UID:
                continue
            model = node["model"]
            params = {p["key"]: p["value"] for p in model.get("url_options", {}).get("params", [])}
            url = base_paths[node["datasourceUid"]] + model["url"]
            response = client.get(url, params=params)
            assert response.status_code == 200, f"{rule['uid']}: GET {url} -> {response.status_code}"
            assert response.json(), f"{rule['uid']}: GET {url} returned no rows"


def test_controller_checkpoint_alert_tracks_latest_attempt_per_cluster():
    (rule,) = [rule for rule in _rules() if rule["uid"] == CHECKPOINT_ALERT_UID]
    sql = rule["data"][0]["model"]["url_options"]["params"][0]["value"]
    database = duckdb.connect()
    database.execute(
        'CREATE TABLE "telemetry_v1.iris" '
        "(cluster VARCHAR, service VARCHAR, name VARCHAR, value DOUBLE, timestamp_ms BIGINT, seq BIGINT)"
    )
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    database.executemany(
        'INSERT INTO "telemetry_v1.iris" VALUES (?, ?, ?, ?, ?, ?)',
        [
            ("cw-rno2a", "iris-controller", CHECKPOINT_METRIC, 0, now_ms - 120_000, 1),
            ("cw-rno2a", "iris-controller", CHECKPOINT_METRIC, 1, now_ms - 60_000, 2),
            ("cw-us-east-02a", "iris-controller", CHECKPOINT_METRIC, 0, now_ms - 30_000, 3),
            ("cw-us-east-08a", "iris-controller", CHECKPOINT_METRIC, 0, now_ms - 14_400_000, 4),
            ("cw-rno2a", "iris-controller", "unrelated_metric", 0, now_ms, 5),
            ("cw-us-west-04a", "iris-controller", CHECKPOINT_METRIC, 0, now_ms - 5_400_000, 6),
        ],
    )

    assert dict(database.execute(sql).fetchall()) == {
        "cw-rno2a": 0,
        "cw-us-east-02a": 1,
        "cw-us-west-04a": 1,
    }
    database.execute('DELETE FROM "telemetry_v1.iris"')
    assert database.execute(sql).fetchall() == []


def test_configured_finelog_query_dependent_alerts_stay_normal_when_query_path_is_unavailable():
    client = _bridge_client(_UnavailableFinelog("marin"))
    base_path = _datasources()["finelog-marin"]

    for rule in _rules():
        if rule["uid"] in {"finelog-fleet-unhealthy", "finelog-relay-stalled"}:
            continue
        for node in rule["data"]:
            if node["datasourceUid"] != "finelog-marin":
                continue
            model = node["model"]
            params = {param["key"]: param["value"] for param in model.get("url_options", {}).get("params", [])}
            url = base_path + model["url"]

            response = client.get(url, params=params)

            assert response.status_code == 200, f"{rule['uid']}: GET {url} -> {response.status_code}"
            assert all(row["value"] == 0 for row in response.json()), rule["uid"]


def test_alert_queries_select_exactly_one_numeric_column():
    # Grafana's table-alert contract: string columns become labels; the single
    # numeric column is what the threshold expression evaluates.
    for rule in _rules():
        for node in rule["data"]:
            if node["datasourceUid"] == EXPRESSION_UID:
                continue
            numeric = [c for c in node["model"]["columns"] if c["type"] == "number"]
            assert len(numeric) == 1, f"{rule['uid']}: expected exactly one numeric column"


def test_policies_reference_provisioned_contact_points():
    contact_points = {point["name"] for point in _load(ALERTING / "contact-points.yaml")["contactPoints"]}
    mute_timings = {timing["name"] for timing in _load(ALERTING / "mute-timings.yaml")["muteTimes"]}
    for policy in _load(ALERTING / "policies.yaml")["policies"]:
        assert policy["receiver"] in contact_points
        for route in policy.get("routes", []):
            assert route["receiver"] in contact_points
            assert set(route.get("mute_time_intervals", ())) <= mute_timings
            assert set(route.get("active_time_intervals", ())) <= mute_timings


def test_warning_alerts_remain_visible_without_notifications():
    (policy,) = _load(ALERTING / "policies.yaml")["policies"]
    routes_by_severity = {
        route["object_matchers"][0][2]: route
        for route in policy["routes"]
        if route["object_matchers"][0][0] == "severity"
    }

    assert routes_by_severity["critical"].get("mute_time_intervals") is None
    assert routes_by_severity["warning"]["mute_time_intervals"] == ["dashboard-only"]
    dashboard_only = next(
        timing for timing in _load(ALERTING / "mute-timings.yaml")["muteTimes"] if timing["name"] == "dashboard-only"
    )
    assert dashboard_only["time_intervals"] == [
        {
            "times": [{"start_time": "00:00", "end_time": "24:00"}],
            "location": "UTC",
        }
    ]


def test_coreweave_storage_capacity_deduplicates_retries_before_paging():
    rule = next(rule for rule in _rules() if rule["uid"] == "coreweave-storage-capacity")
    source, threshold = rule["data"]
    sql = next(param["value"] for param in source["model"]["url_options"]["params"] if param["key"] == "sql")
    sql = sql.replace("CURRENT_TIMESTAMP", "TIMESTAMP '2026-11-20 12:00:00+00:00'")
    database = _storage_usage_database()
    database.executemany(
        'INSERT INTO "storage.usage" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            ("coreweave", metric, zone, bucket, "STANDARD", value, timestamp, timestamp, seq)
            for timestamp, zone, buckets, quota in [
                ("2026-11-20 00:00:00+00", "US-EAST-02A", {"deleted": 0}, 100),
                ("2026-11-20 08:00:00+00", "US-EAST-02A", {"bucket": 40}, 100),
                ("2026-11-20 12:00:00+00", "US-EAST-02A", {"bucket": 60}, 100),
                ("2026-11-20 12:00:00+00", "US-EAST-08A", {"bucket": 120}, 100),
            ]
            for metric, bucket, value in [
                *[("used_bytes", bucket, value) for bucket, value in buckets.items()],
                ("quota_bytes", None, quota),
            ]
            for seq in (1, 2)
        ],
    )

    result = database.execute(sql).fetch_arrow_table().to_pylist()
    assert next(row["value"] for row in result if row["region"] == "US-EAST-02A") > 1
    (numeric_column,) = [column for column in source["model"]["columns"] if column["type"] == "number"]
    evaluator = threshold["model"]["conditions"][0]["evaluator"]
    assert evaluator["type"] == "gt"
    assert sorted((row["region"], row[numeric_column["selector"]]) for row in result) == [
        ("US-EAST-02A", 0.6),
        ("US-EAST-08A", 1.2),
    ]
    assert [row["region"] for row in result if row[numeric_column["selector"]] > evaluator["params"][0]] == [
        "US-EAST-08A"
    ]
    route = _route_for(rule)
    assert route["receiver"] == "ops-critical"
    assert "mute_time_intervals" not in route


@pytest.mark.parametrize(
    ("usage", "hours_before_latest", "quota", "age_hours", "source_lag_hours", "projected_fraction"),
    [
        pytest.param([20, 40, 60, 80], [12, 8, 4, 0], 100, 0, 0, 2.0, id="rapid-growth"),
        pytest.param([20, 21, 22, 23], [12, 8, 4, 0], 100, 0, 0, 0.29, id="ample-headroom"),
        pytest.param([80] * 4, [12, 8, 4, 0], 100, 0, 0, 0.8, id="flat"),
        pytest.param([80, 60, 40, 20], [12, 8, 4, 0], 100, 0, 0, 0.2, id="shrinking"),
        pytest.param([20, 30], [4, 0], 100, 0, 0, 0.3, id="insufficient-history"),
        pytest.param([20, 40, 60, 80], [12, 8, 4, 0], 100, 13, 0, None, id="stale"),
        pytest.param([20, 40, 60, 80], [12, 8, 4, 0], 100, 0, 13, None, id="stale-source"),
        pytest.param([20, 40, 60, 80], [12, 8, 4, 0], 400, 0, 0, 0.5, id="quota-increased"),
        pytest.param(
            [20] * 12 + [20, 30, 40, 50, 60, 70, 80],
            list(range(72, -1, -4)),
            100,
            0,
            0,
            1.4,
            id="recent-acceleration",
        ),
        pytest.param(
            list(range(80, 99, 2)) + [98] * 9,
            list(range(72, -1, -4)),
            100,
            0,
            0,
            1.04,
            id="long-trend",
        ),
        pytest.param([20, 40, 80], [15, 10, 0], 100, 0, 0, 1.76, id="observed-irregular-cadence"),
        pytest.param([20, 40, 80], [15, 10, 0], 100, 8, 0, 2.08, id="forecast-includes-sample-age"),
    ],
)
def test_coreweave_storage_growth_projects_recent_trends(
    usage, hours_before_latest, quota, age_hours, source_lag_hours, projected_fraction
):
    rule = next(rule for rule in _rules() if rule["uid"] == "coreweave-storage-growth")
    source, threshold = rule["data"]
    sql = next(param["value"] for param in source["model"]["url_options"]["params"] if param["key"] == "sql")
    now = datetime(2026, 11, 20, 12, tzinfo=UTC)
    sql = sql.replace("CURRENT_TIMESTAMP", "TIMESTAMP '2026-11-20 12:00:00+00:00'")
    database = _storage_usage_database()
    rows = []
    for hours_ago, sample_usage in zip(hours_before_latest, usage, strict=True):
        timestamp = now - timedelta(hours=hours_ago + age_hours)
        observed_at = timestamp - timedelta(hours=source_lag_hours)
        for metric, bucket, value in [
            ("used_bytes", "bucket-a", sample_usage * 0.4),
            ("used_bytes", "bucket-b", sample_usage * 0.6),
            ("quota_bytes", None, quota if hours_ago == 0 else 100),
        ]:
            # A retried collection supersedes the earlier rows, including its quota.
            for seq, sample in [(1, 1_000_000.0), (2, value)]:
                rows.append(
                    ("coreweave", metric, "US-EAST-02A", bucket, "STANDARD", sample, observed_at, timestamp, seq)
                )
    database.executemany('INSERT INTO "storage.usage" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', rows)

    result = database.execute(sql).fetch_arrow_table().to_pylist()

    if projected_fraction is None:
        assert result == []
    else:
        (row,) = result
        assert (row["region"], row["storage_class"]) == ("US-EAST-02A", "STANDARD")
        assert row["current_value"] == pytest.approx(usage[-1] / quota)
        (numeric_column,) = [column for column in source["model"]["columns"] if column["type"] == "number"]
        value = row[numeric_column["selector"]]
        assert value == pytest.approx(projected_fraction)
        evaluator = threshold["model"]["conditions"][0]["evaluator"]
        assert evaluator["type"] == "gt"
        assert (value > evaluator["params"][0]) == (projected_fraction > 1)


def test_coreweave_storage_growth_does_not_invent_growth_from_replayed_observations():
    rule = next(rule for rule in _rules() if rule["uid"] == "coreweave-storage-growth")
    source = rule["data"][0]
    sql = next(param["value"] for param in source["model"]["url_options"]["params"] if param["key"] == "sql")
    sql = sql.replace("CURRENT_TIMESTAMP", "TIMESTAMP '2026-11-20 12:00:00+00:00'")
    database = _storage_usage_database()
    now = datetime(2026, 11, 20, 12, tzinfo=UTC)
    database.executemany(
        'INSERT INTO "storage.usage" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            ("coreweave", metric, "US-EAST-02A", bucket, "STANDARD", value, now - timedelta(hours=2), collected_at, seq)
            for seq in range(7)
            for collected_at in [now - timedelta(minutes=10 * seq)]
            for metric, bucket, value in [("used_bytes", "bucket", 80 - seq), ("quota_bytes", None, 100)]
        ],
    )

    assert database.execute(sql).fetchall() == [("US-EAST-02A", "STANDARD", 0.8, 0.8, 0.8)]


def test_coreweave_storage_headroom_warns_when_quota_may_run_out_within_72_hours():
    rule = next(rule for rule in _rules() if rule["uid"] == "coreweave-storage-headroom")
    source, threshold = rule["data"]
    sql = next(param["value"] for param in source["model"]["url_options"]["params"] if param["key"] == "sql")
    sql = sql.replace("CURRENT_TIMESTAMP", "TIMESTAMP '2026-11-20 12:00:00+00:00'")
    now = datetime(2026, 11, 20, 12, tzinfo=UTC)
    database = _storage_usage_database()
    database.executemany(
        'INSERT INTO "storage.usage" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            ("coreweave", metric, zone, bucket, storage_class, value, timestamp, timestamp, 1)
            for zone, storage_class, age_hours, samples in [
                ("US-EAST-02A", "STANDARD", 0, [58, 62, 66, 70]),  # Exhausts in 60 hours.
                ("US-EAST-02A", "INFREQUENT", 0, [95, 95, 95, 95]),
                ("US-EAST-04A", "STANDARD", 0, [77, 79, 81, 83]),  # Exhausts in 68 hours.
                ("US-EAST-06A", "STANDARD", 0, [75, 77, 79, 81]),  # Exhausts in 76 hours.
                ("US-EAST-08A", "STANDARD", 0, [74, 80, 86, 92]),  # Exhausts in about 11 hours.
                ("US-WEST-01A", "STANDARD", 0, [99, 98, 97, 96]),
                ("US-WEST-02A", "STANDARD", 0, [98, 99, 100, 101]),  # Already over quota.
                ("US-WEST-04A", "STANDARD", 13, [74, 80, 86, 92]),
            ]
            for hours_ago, usage in zip((24, 16, 8, 0), samples, strict=True)
            for timestamp in [now - timedelta(hours=hours_ago + age_hours)]
            for metric, bucket, value in [("used_bytes", "bucket", usage), ("quota_bytes", None, 100)]
        ],
    )

    result = database.execute(sql).fetch_arrow_table().to_pylist()
    (numeric_column,) = [column for column in source["model"]["columns"] if column["type"] == "number"]
    evaluator = threshold["model"]["conditions"][0]["evaluator"]
    assert evaluator["type"] == "gte"
    assert sorted(
        (row["region"], row["storage_class"])
        for row in result
        if (value := row[numeric_column["selector"]]) is not None and value >= evaluator["params"][0]
    ) == [("US-EAST-02A", "STANDARD"), ("US-EAST-04A", "STANDARD"), ("US-EAST-08A", "STANDARD")]


def test_coreweave_storage_warning_routes():
    growth = next(rule for rule in _rules() if rule["uid"] == "coreweave-storage-growth")
    growth_route = _route_for(growth)
    assert growth_route["receiver"] == "ops-slack"
    assert not growth_route.get("active_time_intervals")
    assert not growth_route.get("mute_time_intervals")

    headroom = next(rule for rule in _rules() if rule["uid"] == "coreweave-storage-headroom")
    headroom_route = _route_for(headroom)
    assert headroom_route["receiver"] == "ops-slack"
    assert headroom_route.get("active_time_intervals")
    assert not headroom_route.get("mute_time_intervals")


def test_coreweave_storage_alert_notifies_slack_when_collection_is_missing_for_12_hours():
    (rule,) = [rule for rule in _rules() if rule["uid"] == "coreweave-storage-telemetry-stale"]
    source, threshold = rule["data"]
    sql = next(param["value"] for param in source["model"]["url_options"]["params"] if param["key"] == "sql")

    assert rule["for"] == "5m"
    assert rule["noDataState"] == "OK"
    assert rule["labels"] == {"severity": "warning", "notification": "slack"}
    assert {column["selector"] for column in source["model"]["columns"]} == {"value"}
    assert threshold["model"]["conditions"][0]["evaluator"] == {"type": "gt", "params": [0]}

    sql = sql.replace("CURRENT_TIMESTAMP", "TIMESTAMP '2026-08-27 12:00:00+00:00'")
    for collected_at, expected in [
        ("2026-08-27 10:00:00+00", []),
        ("2026-08-26 23:00:00+00", [(1,)]),
    ]:
        database = _storage_usage_database()
        database.execute(
            'INSERT INTO "storage.usage" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            ("coreweave", "used_bytes", "US-EAST-02A", "bucket", "STANDARD", 80.0, collected_at, collected_at, 1),
        )
        assert database.execute(sql).fetchall() == expected


def test_every_delivered_alert_uses_the_loom_bridge():
    """Both receivers open a Loom session on the Slack thread they announce."""
    points = {point["name"]: point for point in _load(ALERTING / "contact-points.yaml")["contactPoints"]}
    assert {receiver["type"] for receiver in points["ops-critical"]["receivers"]} == {"email", "webhook"}
    assert {receiver["type"] for receiver in points["ops-slack"]["receivers"]} == {"webhook"}
    slack_receivers = [r for point in points.values() for r in point["receivers"] if r["type"] == "slack"]
    assert slack_receivers == [], "a Slack receiver would post a second message Loom cannot route"

    (loom,) = [receiver for receiver in points["ops-critical"]["receivers"] if receiver["type"] == "webhook"]
    assert loom["settings"] == {"url": "http://127.0.0.1:8081/alerts/loom", "httpMethod": "POST"}
    (fallback,) = points["ops-slack"]["receivers"]
    assert fallback["settings"] == {"url": "http://127.0.0.1:8081/alerts/loom", "httpMethod": "POST"}


def test_finelog_health_alert_pages_critical_after_five_minutes():
    (rule,) = [rule for rule in _rules() if rule["uid"] == "finelog-fleet-unhealthy"]
    assert rule["for"] == "5m"
    assert rule["labels"]["severity"] == "critical"
    assert rule["data"][0]["datasourceUid"] == "finelog-marin"
    assert rule["data"][0]["model"]["url"] == "/alerts/fleet_health"


def test_finelog_relay_alert_pages_stalled_or_missing_namespaces():
    (rule,) = [rule for rule in _rules() if rule["uid"] == "finelog-relay-stalled"]
    assert rule["for"] == "2m"
    assert rule["labels"]["severity"] == "critical"
    assert rule["noDataState"] == "Alerting"
    assert rule["data"][0]["model"]["url"] == "/alerts/relay_status"


def test_node_deadlock_alert_pages_critical_after_five_minutes():
    (rule,) = [rule for rule in _rules() if rule["uid"] == "k8s-node-kernel-deadlock"]
    assert rule["for"] == "5m"
    assert rule["labels"]["severity"] == "critical"
    assert rule["data"][0]["model"]["url"] == "/alerts/node_deadlocks"


def test_zephyr_stall_alert_is_a_warning_after_five_minutes():
    (rule,) = [rule for rule in _rules() if rule["uid"] == "zephyr-pipeline-progress-stalled"]
    assert rule["for"] == "5m"
    assert rule["labels"]["severity"] == "warning"
    assert rule["data"][0]["model"]["url"] == "/alerts/zephyr_stalls"


def test_training_stall_alert_pages_each_hero_run_after_five_minutes():
    (rule,) = [rule for rule in _rules() if rule["uid"] == "training-progress-stalled"]
    assert rule["for"] == "5m"
    assert "isPaused" not in rule
    assert rule["labels"] == {
        "severity": "critical",
        "notification": "hero-run",
        "operator_behavior": "hero",
    }
    assert rule["data"][0]["model"]["url"] == "/alerts/training_stalls"

    route = _route_for(rule)
    assert route["receiver"] == "ops-critical"
    assert route["group_by"] == ["alertname", "run"]
    assert {column["selector"] for column in rule["data"][0]["model"]["columns"]} >= {"run", "job"}


def test_training_loss_alert_selects_the_hero_operator_behavior():
    (rule,) = [rule for rule in _rules() if rule["uid"] == "training-loss-spike"]

    assert rule["labels"] == {
        "severity": "critical",
        "notification": "hero-run",
        "operator_behavior": "hero",
    }


def test_run_health_alerts_split_paging_from_announcing():
    # The hero on-call policy pages for a lost run or an unstable optimizer, and
    # announces the routing, throughput, and Iris signals an operator reads.
    rules = {rule["uid"]: rule for rule in _rules()}
    paging = ("training-telemetry-gone", "training-optimizer-unstable")
    for uid in paging:
        assert rules[uid]["labels"] == {
            "severity": "critical",
            "notification": "hero-run",
            "operator_behavior": "hero",
        }
        assert rules[uid]["for"] == "5m"
    assert rules["training-run-health-degraded"]["labels"] == {"severity": "warning", "notification": "slack"}

    urls = {uid: rules[uid]["data"][0]["model"]["url"] for uid in (*paging, "training-run-health-degraded")}
    assert urls == {
        "training-telemetry-gone": "/alerts/training_telemetry",
        "training-optimizer-unstable": "/alerts/training_optimizer",
        "training-run-health-degraded": "/alerts/training_health",
    }


def test_announcing_run_health_reaches_slack_with_a_triage_session():
    # severity=warning alone is muted by dashboard-only, so the announcing rule
    # needs the notification=slack route, which is matched first and unmuted.
    (rule,) = [rule for rule in _rules() if rule["uid"] == "training-run-health-degraded"]
    route = _route_for(rule)

    assert route["object_matchers"] == [["notification", "=", "slack"]]
    assert route["receiver"] == "ops-slack"
    assert "mute_time_intervals" not in route


def test_clusters_dashboard_shows_finelog_fleet_health():
    (panel,) = [
        panel
        for panel in _all_panels(_stitched_dashboards()["clusters.json"])
        if any(target.get("url") == "/fleet_health" for target in panel.get("targets", []))
    ]
    assert panel["datasource"]["uid"] == "finelog-marin"
    selectors = {column["selector"] for column in panel["targets"][0]["columns"]}
    assert {"cluster", "server", "responsive", "ready", "desired", "latency_ms"} <= selectors


def test_clusters_dashboard_shows_finelog_forwarding_failures_and_drops():
    panels = {panel.get("title"): panel for panel in _all_panels(_stitched_dashboards()["clusters.json"])}
    panel = panels["Finelog forwarding failures and drops"]
    sql = _panel_sql({"panels": [panel]})[0]

    assert 'FROM "telemetry_v1.finelog"' in sql
    assert "name = 'forwarding_batches'" in sql
    assert "json_get(attributes_json, 'outcome') <> 'accepted'" in sql
    assert "name = 'forwarding_seq_positions'" in sql
    assert "'permanent_rejection', 'retention_eviction'" in sql
    assert panel["datasource"]["uid"] == "finelog-marin"


def test_clusters_dashboard_shows_node_deadlock_and_reboot_state():
    (target,) = [
        target
        for panel in _all_panels(_stitched_dashboards()["clusters.json"])
        for target in panel.get("targets", [])
        if target.get("url") == "/nodes"
    ]
    selectors = {column["selector"] for column in target["columns"]}
    assert {
        "cluster",
        "node",
        "ready",
        "unschedulable",
        "kernel_deadlock",
        "deadlock_reason",
        "cordon_reason",
        "pending_phase",
    } <= selectors


def test_node_details_dashboard_combines_live_state_and_hardware_history():
    dashboard = _stitched_dashboards()["nodes.json"]
    panels = _all_panels(dashboard)
    state_target = next(
        target for panel in panels for target in panel.get("targets", []) if target.get("url") == "/nodes"
    )
    selectors = {column["selector"] for column in state_target["columns"]}
    assert {
        "cluster",
        "node",
        "node_pool",
        "instance_type",
        "gpu_model",
        "gpu_capacity",
        "ready",
        "unschedulable",
        "rack_name",
        "rack_slot",
        "ib_fabric",
        "ib_speed",
    } <= selectors


def test_node_pools_dashboard_reads_live_node_pool_state():
    dashboard = _stitched_dashboards()["node_pools.json"]
    targets = [target for panel in _all_panels(dashboard) for target in panel.get("targets", [])]

    assert targets
    assert {target["url"] for target in targets} == {"/node_pools"}
    table_target = next(target for target in targets if len(target["columns"]) > 1)
    selectors = {column["selector"] for column in table_target["columns"]}
    assert {
        "cluster",
        "node_pool",
        "instance_type",
        "compute_class",
        "current_nodes",
        "target_nodes",
        "missing_nodes",
        "in_progress_nodes",
        "queued_nodes",
        "at_target",
        "capacity_available",
        "under_quota",
        "problems",
    } <= selectors


def test_accelerators_dashboard_shows_per_gpu_sm_raster_and_temperature_distribution():
    dashboard = _stitched_dashboards()["accelerators.json"]
    heatmaps = [panel for panel in _all_panels(dashboard) if panel.get("type") == "heatmap"]
    (sm_panel,) = [panel for panel in _all_panels(dashboard) if panel.get("options", {}).get("view") == "sm"]

    assert len(heatmaps) == 1
    (temperature_panel,) = heatmaps
    assert not temperature_panel["options"]["calculate"]
    assert sm_panel["type"] == "marin-infra-panel"
    assert sm_panel["maxDataPoints"] == 100
    assert {column["selector"] for column in sm_panel["targets"][0]["columns"]} == {
        "t",
        "cluster",
        "node",
        "gpu",
        "sm_utilization",
    }
    assert (
        next(param["value"] for param in sm_panel["targets"][0]["url_options"]["params"] if param["key"] == "view")
        == "sm"
    )
    assert (
        next(
            param["value"]
            for param in temperature_panel["targets"][0]["url_options"]["params"]
            if param["key"] == "view"
        )
        == "temperature_distribution"
    )


def test_storage_dashboard_shows_latest_coreweave_bucket_bytes():
    dashboard = _stitched_dashboards()["storage.json"]
    panels = {panel["title"]: panel for panel in _all_panels(dashboard)}
    bucket_panel = panels["CoreWeave object storage by bucket"]
    quota_panel = panels["CoreWeave zone quota usage"]
    sql_by_panel = {title: _panel_sql({**dashboard, "panels": [panel]})[0] for title, panel in panels.items()}

    assert bucket_panel["type"] == "timeseries"
    assert bucket_panel["fieldConfig"]["defaults"]["unit"] == "bytes"
    assert bucket_panel["datasource"]["uid"] == "finelog-marin"
    bucket_sql = sql_by_panel[bucket_panel["title"]]
    assert 'FROM "storage.usage"' in bucket_sql
    assert "provider = 'coreweave'" in bucket_sql
    assert "metric = 'used_bytes'" in bucket_sql
    assert "PARTITION BY observed_at, provider, metric, zone, bucket, storage_class ORDER BY seq DESC" in bucket_sql

    assert quota_panel["type"] == "timeseries"
    assert quota_panel["fieldConfig"]["defaults"]["unit"] == "percentunit"
    quota_sql = sql_by_panel[quota_panel["title"]]
    assert 'FROM "storage.usage"' in quota_sql
    assert "metric IN ('used_bytes', 'quota_bytes')" in quota_sql
    assert "usage_bytes / NULLIF(quota_bytes, 0) AS value" in quota_sql
    for source in ("home.json", "infra.json"):
        (link,) = [link for link in _stitched_dashboards()[source]["links"] if link["url"] == "/d/marin-storage"]
        assert not link["keepTime"]


def test_clusters_dashboard_shows_finelog_pods_storage_and_events():
    targets = [
        target for panel in _all_panels(_stitched_dashboards()["clusters.json"]) for target in panel.get("targets", [])
    ]

    assert {("/fleet_health", "backend"), ("/finelog", "backend"), ("/finelog_events", "backend")} <= {
        (target["url"], target.get("parser")) for target in targets
    }
    pod_target = next(target for target in targets if target["url"] == "/finelog")
    selectors = {column["selector"] for column in pod_target["columns"]}
    assert {
        "cluster",
        "namespace",
        "pod",
        "node",
        "restarts",
        "cpu_request",
        "cpu_limit",
        "memory_request",
        "memory_limit",
        "startup_probe",
        "pvc",
        "storage_class",
        "storage_capacity",
    } <= selectors


def test_dashboard_filter_expressions_reference_selected_columns():
    # Infinity's backend parser applies filterExpression to the frame built from
    # `columns`, so every field a filter references must also be selected.
    literals = {"true", "false", "null"}
    for name, dashboard in _stitched_dashboards().items():
        for panel in _all_panels(dashboard):
            for target in panel.get("targets", []):
                expression = target.get("filterExpression")
                if not expression:
                    continue
                columns = target.get("columns", [])
                selected = {c["text"] for c in columns} | {c["selector"] for c in columns}
                fields = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", re.sub(r"'[^']*'", "", expression))) - literals
                missing = fields - selected
                assert not missing, f"{name} panel {panel.get('id')}: filter references unselected {missing}"


def test_dashboard_datasource_uids_are_provisioned():
    # A mixed panel names no datasource of its own; each of its targets carries one, and
    # those are the ones that have to exist.
    uids = set(_datasources())
    for name, dashboard in _stitched_dashboards().items():
        for panel in _all_panels(dashboard):
            uid = (panel.get("datasource") or {}).get("uid")
            if uid == MIXED_DATASOURCE:
                targets = panel.get("targets", [])
                named = [(target.get("datasource") or {}).get("uid") for target in targets]
                assert all(named), f"{name} panel {panel.get('id')}: mixed target without a datasource"
                assert set(named) <= uids, f"{name} panel {panel.get('id')}: unknown datasource in {named}"
                continue
            if uid is None or uid.startswith("${"):  # row panels / template variables
                continue
            assert uid in uids, f"{name} panel {panel.get('id')}: unknown datasource {uid!r}"


def test_status_page_has_each_required_source():
    dashboard = _stitched_dashboards()["infra.json"]
    (panel,) = dashboard["panels"]
    targets = {target["refId"]: target for target in panel["targets"]}

    assert panel["datasource"]["uid"] == "status"
    assert {ref_id: target["url"] for ref_id, target in targets.items()} == {
        "N": "/github/nightlies",
        "G": "/github/builds",
        "W": "/iris/marin/workers",
        "T": "/wandb/report/train-loss",
        "L": "/wandb/report/paloma-macro-loss",
        "M": "/wandb/report/mfu",
    }


def test_stat_panels_use_grafana_reduce_options_schema():
    for name, dashboard in _stitched_dashboards().items():
        for panel in _all_panels(dashboard):
            if panel.get("type") != "stat":
                continue
            reduce_options = panel.get("options", {}).get("reduceOptions", {})
            assert "calc" not in reduce_options, f"{name} panel {panel['id']}: use calcs, not calc"
            assert reduce_options.get("calcs"), f"{name} panel {panel['id']}: missing reduction"


def test_telemetry_queries_bound_their_window_with_foldable_macros():
    # Time-scoped queries need foldable bounds for segment pruning. A direct bigint-to-
    # timestamp comparison such as `timestamp_ms >= {{from}}` cannot prune segments. No
    # panel is exempt: whole-run history comes from W&B, not from an unbounded scan.
    unbounded: list[tuple[str, str]] = []
    for name, dashboard in _stitched_dashboards().items():
        for sql in _panel_sql(dashboard):
            if '"telemetry_v1' not in sql:
                continue
            if "timestamp_ms >= CAST(EXTRACT(EPOCH FROM" not in sql:
                unbounded.append((name, sql))
                continue
            assert "timestamp_ms < CAST(EXTRACT(EPOCH FROM" in sql, name
            assert "timestamp_ms >= {{from}}" not in sql, name

    assert unbounded == []


def test_cluster_column_is_only_referenced_quoted_or_as_an_alias():
    # finelog's SQL parser rejects a bare `cluster` identifier anywhere but the first
    # select-list position -- `SELECT ts AS t, cluster FROM ...` fails to parse. Quoting
    # it sidesteps the keyword entirely.
    bare = re.compile(r'(?<![\w"])cluster(?![\w"])')
    for name, dashboard in _stitched_dashboards().items():
        for sql in _panel_sql(dashboard):
            interpolated = re.sub(r"\$\{[^}]*\}", "?", sql)
            for match in bare.finditer(interpolated):
                preceding = interpolated[: match.start()].rstrip()
                assert preceding.endswith(" AS"), f"{name}: unquoted `cluster` in {sql[:160]!r}"


def test_every_sql_selector_has_a_matching_variable():
    # A selector interpolated into SQL but never declared reaches finelog as literal
    # `${name:sqlstring}` and the panel fails to parse. Shared fragments make this easy
    # to hit: a dashboard adopting one inherits its filters.
    for name, dashboard in _stitched_dashboards().items():
        variables = {variable["name"] for variable in dashboard.get("templating", {}).get("list", [])}
        for sql in _panel_sql(dashboard):
            for variable in re.findall(r"\$\{(\w+):sqlstring\}", sql):
                assert variable in variables, f"{name}: ${variable} used but not declared"


def test_every_queried_panel_says_what_it_measures():
    # A panel's description is the only place the dashboard says what its series mean.
    for name, dashboard in _stitched_dashboards().items():
        for panel in _all_panels(dashboard):
            queries_sql = any(
                param["key"] == "sql"
                for target in panel.get("targets", [])
                for param in target.get("url_options", {}).get("params", [])
            )
            if not panel.get("title") or not queries_sql:
                continue
            assert panel.get("description", "").strip(), f"{name}: {panel['title']} has no description"


def test_dashboard_links_point_at_provisioned_dashboards():
    # Deleting a dashboard silently strands every nav link that named it.
    uids = {dashboard["uid"] for dashboard in _stitched_dashboards().values()}
    for name, dashboard in _stitched_dashboards().items():
        for link in dashboard.get("links", []):
            url = link["url"]
            if not url.startswith("/d/"):
                continue
            assert url.removeprefix("/d/").split("/")[0] in uids, f"{name}: dead link {url}"


def test_cluster_variable_lists_every_configured_cluster():
    # A cluster missing from the dropdown is invisible on every dashboard, so the list
    # tracks the clusters the bridge actually serves.
    expected = {cluster.name for cluster in CLUSTERS} | {cluster.name for cluster in K8S_CLUSTERS}
    for name, dashboard in _stitched_dashboards().items():
        variables = {v["name"]: v for v in dashboard.get("templating", {}).get("list", [])}
        if "cluster" not in variables:
            continue
        assert set(variables["cluster"]["query"].split(",")) == expected, name


def test_training_run_selector_uses_a_fixed_discovery_window():
    dashboard = _stitched_dashboards()["training.json"]
    variable = next(variable for variable in dashboard["templating"]["list"] if variable["name"] == "run")
    sql = next(
        param["value"] for param in variable["query"]["infinityQuery"]["url_options"]["params"] if param["key"] == "sql"
    )
    at = datetime(2026, 8, 26, 12, tzinfo=UTC)
    database = duckdb.connect()
    database.execute(
        'CREATE TABLE "levanter.metrics"('
        "run_id VARCHAR, step BIGINT, name VARCHAR, process_index BIGINT, timestamp_ms BIGINT)"
    )
    database.executemany(
        'INSERT INTO "levanter.metrics" VALUES (?, ?, ?, ?, ?)',
        [
            ("recent-run", 100, "phase", 0, int((at.timestamp() - 3_600) * 1_000)),
            ("old-run", 200, "phase", 0, int((at.timestamp() - 3 * 86_400) * 1_000)),
            ("other-metric-only", 300, "train_loss", 0, int((at.timestamp() - 1_800) * 1_000)),
            ("other-process-only", 400, "phase", 1, int((at.timestamp() - 1_800) * 1_000)),
        ],
    )
    sql = sql.replace("now()", "TIMESTAMP '2026-08-26 12:00:00+00:00'")
    sql = sql.replace("{{from}}", "TIMESTAMP '2026-08-19 12:00:00+00:00'")
    sql = sql.replace("{{to}}", "TIMESTAMP '2026-08-26 12:00:00+00:00'")

    assert database.execute(sql).fetchall() == [("recent-run",)]


def test_cluster_series_keep_one_colour_across_dashboards():
    # Colour follows the entity, not its rank: a cluster filtered out of one panel must
    # not repaint the survivors, and the same cluster reads the same on every dashboard.
    colours: dict[str, str] = {}
    for name, dashboard in _stitched_dashboards().items():
        for panel in _all_panels(dashboard):
            for override in panel.get("fieldConfig", {}).get("overrides", []):
                series = override["matcher"].get("options")
                if series not in {cluster.name for cluster in CLUSTERS} | {c.name for c in K8S_CLUSTERS}:
                    continue
                (colour,) = [p["value"]["fixedColor"] for p in override["properties"] if p["id"] == "color"]
                assert colours.setdefault(series, colour) == colour, f"{name}: {series} changes colour"
    assert len(colours) >= len(CLUSTERS)


def test_training_loss_by_attempt_separates_process_incarnations():
    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE "levanter.metrics"(
            run_id VARCHAR, cluster VARCHAR, job_id VARCHAR, execution_uid VARCHAR,
            process_index VARCHAR, name VARCHAR, value DOUBLE, step BIGINT,
            timestamp_ms BIGINT, seq BIGINT
        )
        """
    )
    at = int(datetime(2026, 8, 20, 12, tzinfo=UTC).timestamp() * 1000)
    database.executemany(
        "INSERT INTO \"levanter.metrics\" VALUES ('hero-run', 'cw-a', NULL, ?, '0', 'train_loss', ?, 1, ?, ?)",
        [
            ("iris:controller-attempt-first", 2.0, at, 1),
            ("iris:controller-attempt-first", 1.8, at + 10_000, 2),
            ("iris:controller-attempt-second", 2.4, at + 20_000, 3),
        ],
    )
    dataset = training_overview_dataset("hero-run", at, at + 60_000, 60_000)
    sql = f"WITH training_rows AS ({dataset.sources[0].sql}) {dataset.views['loss']}"

    assert database.execute(sql).fetchall() == [
        (at, "iris:controller-attempt-first", 1.9),
        (at, "iris:controller-attempt-second", 2.4),
    ]


def test_training_loss_by_step_reads_the_whole_run_from_wandb():
    # finelog evicts telemetry segments once telemetry_v1 passes its storage policy, so
    # no finelog query reaches step 0. Join the panel's datasource base path with its
    # URL and GET it for real, against a stubbed W&B.
    dashboard = _stitched_dashboards()["training.json"]
    panel = next(panel for panel in _all_panels(dashboard) if panel["title"] == "Training loss by step")
    (target,) = panel["targets"]
    params = {param["key"]: param["value"] for param in target["url_options"]["params"]}
    params["run"] = "hero-run"  # Grafana interpolates ${run} before the request leaves it

    history = {"data": {"project": {"run": {"sampledHistory": [[{"_step": 0, "train/loss": 3.1}]]}}}}
    wandb_source = WandbSource(timeout=5.0)
    wandb_source._client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=history)),
        headers={"content-type": "application/json"},
    )
    client = TestClient(
        create_app(bridge_config(), {}, {}, GithubSource(auth=None, timeout=5.0), K8sFleet(()), wandb_source)
    )

    response = client.get(_datasources()[panel["datasource"]["uid"]] + target["url"], params=params)

    assert response.status_code == 200
    (row,) = response.json()
    assert (row["run"], row["step"], row["value"]) == ("hero-run", 0, 3.1)
    # Infinity renames each selector to its text, and the trend panel plots that name.
    columns = {column["selector"]: column["text"] for column in target["columns"]}
    assert set(columns) <= set(row)
    assert panel["options"]["xField"] in columns.values()


def test_training_execution_health_uses_the_current_attempt_and_iris_state():
    dashboard = _stitched_dashboards()["training.json"]
    panel = next(panel for panel in _all_panels(dashboard) if panel["title"] == "Execution health")
    initialization_age = next(
        override
        for override in panel["fieldConfig"]["overrides"]
        if override["matcher"]["options"] == "initialization age"
    )
    thresholds = next(field for field in initialization_age["properties"] if field["id"] == "thresholds")
    assert [step["value"] for step in thresholds["value"]["steps"]] == [None, 2700, 3600]
    database = duckdb.connect()
    database.execute("CREATE MACRO to_timestamp_millis(value) AS to_timestamp(value / 1000.0)")
    database.execute(
        """
        CREATE TABLE telemetry_v1(
            service VARCHAR,
            run_id VARCHAR,
            cluster VARCHAR,
            job_id VARCHAR,
            execution_uid VARCHAR,
            process_index VARCHAR,
            name VARCHAR,
            value DOUBLE,
            step BIGINT,
            timestamp_ms BIGINT,
            seq BIGINT
        )
        """
    )
    _create_levanter_stream_view(database)
    fixed_now_ms = int(datetime(2026, 8, 21, 12, tzinfo=UTC).timestamp() * 1000)
    database.executemany(
        "INSERT INTO telemetry_v1 VALUES ('levanter', ?, 'cw-a', ?, ?, ?, 'phase', ?, NULL, ?, ?)",
        [
            ("hero-run", "/marin/hero-run-coord/train", "attempt-old", "0", 1, fixed_now_ms - 80 * 60_000, 1),
            ("hero-run", "/marin/hero-run-coord/train", "attempt-old", "0", 1, fixed_now_ms - 2 * 60_000, 2),
            (
                "hero-run",
                "/marin/hero-run-coord/train",
                "attempt-current",
                "0",
                0,
                fixed_now_ms - 4 * 60 * 60_000,
                1,
            ),
            ("hero-run", "/marin/hero-run-coord/train", "attempt-current", "0", 1, fixed_now_ms - 60_000, 3),
            ("hero-run", "/marin/hero-run-coord/train", "attempt-replica", "1", 1, fixed_now_ms - 30_000, 4),
            ("other-run", "/u/other-run-coord/train", "other-attempt", "0", 1, fixed_now_ms - 20_000, 5),
        ],
    )
    database.execute(
        """
        CREATE TABLE "iris.task_state"(
            cluster VARCHAR,
            root_job_id VARCHAR,
            ts TIMESTAMPTZ,
            pending BIGINT,
            assigned BIGINT,
            building BIGINT,
            running BIGINT
        )
        """
    )
    database.executemany(
        'INSERT INTO "iris.task_state" VALUES (?, ?, ?, ?, ?, ?, ?)',
        [
            ("cw-a", "/marin/hero-run-coord", datetime(2026, 8, 21, 11, 50, tzinfo=UTC), 4, 3, 2, 160),
            ("cw-a", "/marin/hero-run-coord-1", datetime(2026, 8, 21, 11, 59, 30, tzinfo=UTC), 1, 2, 3, 170),
            ("cw-b", "/marin/hero-run-coord", datetime(2026, 8, 21, 11, 59, 40, tzinfo=UTC), 0, 0, 0, 176),
            ("cw-a", "/u/other-run-coord", datetime(2026, 8, 21, 11, 59, 45, tzinfo=UTC), 0, 0, 0, 176),
        ],
    )

    dataset = training_overview_dataset("hero-run", fixed_now_ms - 90 * 60_000, fixed_now_ms, 60_000)
    sql_by_ref = {
        "A": (
            f"WITH attempts AS ({dataset.sources[1].sql.replace('FIRST_VALUE(', 'FIRST(')}) "
            f"{dataset.views['execution_attempt']}"
        ),
        "B": dataset.sources[2].sql,
        "C": dataset.sources[3].sql,
    }
    database.execute(
        """
        CREATE TABLE "iris.task_event"(
            cluster VARCHAR,
            task_id VARCHAR,
            attempt_id BIGINT,
            reason VARCHAR,
            ts TIMESTAMPTZ
        )
        """
    )
    database.executemany(
        'INSERT INTO "iris.task_event" VALUES (?, ?, ?, ?, ?)',
        [
            (
                "cw-a",
                "/marin/hero-run-coord/train/0",
                0,
                "TaskRetryScheduled",
                datetime(2026, 8, 21, 11, 50, tzinfo=UTC),
            ),
            (
                "cw-a",
                "/marin/hero-run-coord-1/train/1",
                1,
                "CoscheduledSiblingRequeued",
                datetime(2026, 8, 21, 11, 59, tzinfo=UTC),
            ),
            (
                "cw-a",
                "/marin/hero-run-coord/train/2",
                0,
                "TaskRunning",
                datetime(2026, 8, 21, 11, 59, 30, tzinfo=UTC),
            ),
            (
                "cw-b",
                "/marin/hero-run-coord/train/3",
                0,
                "TaskRetryScheduled",
                datetime(2026, 8, 21, 11, 59, 40, tzinfo=UTC),
            ),
            (
                "cw-a",
                "/u/other-run-coord/train/0",
                0,
                "TaskRetryScheduled",
                datetime(2026, 8, 21, 11, 59, 45, tzinfo=UTC),
            ),
        ],
    )

    assert database.execute(sql_by_ref["A"]).fetchall() == [(14_400.0, None)]
    assert database.execute(sql_by_ref["B"]).fetchall() == [(169, 160, 4, 3, 2, 600.0)]
    assert database.execute(sql_by_ref["C"]).fetchall() == [(1, 600.0)]

    database.execute("UPDATE telemetry_v1 SET value = 0 WHERE execution_uid = 'attempt-current' AND seq = 3")
    assert database.execute(sql_by_ref["A"]).fetchall() == [(14_400.0, 14_400.0)]


def test_training_status_reads_whole_run_active_time_from_wandb():
    # Eviction bounds any finelog answer to the retained window, so the run totals come
    # from W&B, whose `_runtime` carries across restarts. Join the target's datasource
    # base path with its URL and GET it for real, against a stubbed W&B.
    dashboard = _stitched_dashboards()["training.json"]
    panel = next(panel for panel in _all_panels(dashboard) if panel["title"] == "Run status")
    assert panel["datasource"]["uid"] == MIXED_DATASOURCE
    target = next(target for target in panel["targets"] if target["refId"] == "B")
    params = {param["key"]: param["value"] for param in target["url_options"]["params"]}
    params["run"] = "hero-run"  # Grafana interpolates ${run} before the request leaves it

    run = {
        "state": "running",
        "createdAt": "2026-08-20T02:00:00Z",
        "heartbeatAt": "2026-08-24T02:00:00Z",
        "summaryMetrics": json.dumps({"_runtime": 90 * 3_600, "_timestamp": 1_787_561_529}),
    }
    wandb_source = WandbSource(timeout=5.0)
    wandb_source._client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"data": {"project": {"run": run}}})),
        headers={"content-type": "application/json"},
    )
    client = TestClient(
        create_app(bridge_config(), {}, {}, GithubSource(auth=None, timeout=5.0), K8sFleet(()), wandb_source)
    )

    response = client.get(_datasources()[target["datasource"]["uid"]] + target["url"], params=params)

    assert response.status_code == 200
    (row,) = response.json()
    # Four days of wall clock, ninety hours of them running.
    assert (row["active_seconds"], row["active_share"]) == (324_000.0, 0.9375)
    assert {column["selector"] for column in target["columns"]} <= set(row)
    # The projected finish rides on the same target as epoch milliseconds, which only the
    # date unit makes readable in a stat tile.
    finish = next(
        override
        for override in panel["fieldConfig"]["overrides"]
        if override["matcher"]["options"] == "projected finish"
    )
    assert {field["id"]: field["value"] for field in finish["properties"]} == {"unit": "dateTimeAsIso"}


def test_training_attempts_table_links_the_newest_attempt_to_iris():
    dashboard = _stitched_dashboards()["training.json"]
    panel = next(panel for panel in _all_panels(dashboard) if panel["title"] == "Attempts")
    (target,) = panel["targets"]
    overrides = {
        override["matcher"]["options"]: {field["id"]: field["value"] for field in override["properties"]}
        for override in panel["fieldConfig"]["overrides"]
    }

    # Grafana percent-encodes an interpolated value, so the job root goes in raw and
    # comes out as the single path segment the Iris route expects. The cluster rides in
    # a column the table keeps but does not draw; a transformation that dropped it would
    # take half the link with it.
    (link,) = overrides["job"]["links"]
    assert link["url"] == "https://iris.oa.dev/#/job/${__data.fields.job}?cluster=${__data.fields.iris_cluster}"
    assert overrides["iris_cluster"]["custom.hideFrom"]["viz"] is True
    assert "iris_cluster" in {column["text"] for column in target["columns"]}

    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE "levanter.metrics"(
            service VARCHAR,
            run_id VARCHAR,
            cluster VARCHAR,
            job_id VARCHAR,
            execution_uid VARCHAR,
            process_index VARCHAR,
            name VARCHAR,
            value DOUBLE,
            step BIGINT,
            timestamp_ms BIGINT,
            seq BIGINT
        )
        """
    )
    hour = 3_600_000
    at = int(datetime(2026, 8, 21, 12, tzinfo=UTC).timestamp() * 1000)
    database.executemany(
        "INSERT INTO \"levanter.metrics\" VALUES ('levanter', ?, ?, ?, ?, ?, 'phase', 1, NULL, ?, ?)",
        [
            # An attempt that ran two hours on a CoreWeave cluster and then failed.
            ("hero-run", "cw-a", "/marin/hero-run-coord/train", "attempt-one", "0", at - 6 * hour, 1),
            ("hero-run", "cw-a", "/marin/hero-run-coord/train", "attempt-one", "0", at - 4 * hour, 2),
            # Its successor, a fresh job on the hub, whose rows carry no origin cluster.
            ("hero-run", "", "/marin/hero-run-coord-2/train", "attempt-two", "0", at - 2 * hour, 3),
            ("hero-run", "", "/marin/hero-run-coord-2/train", "attempt-two", "0", at - hour, 4),
            # A replica of that attempt, and another run: neither is a row of this table.
            ("hero-run", "", "/marin/hero-run-coord-2/train", "attempt-two-replica", "1", at - hour, 5),
            ("other-run", "cw-a", "/u/other-run-coord/train", "other-attempt", "0", at - hour, 6),
        ],
    )
    dataset = training_overview_dataset("hero-run", at - 3 * hour, at, 60_000)
    sql = f"WITH attempts AS ({dataset.sources[1].sql.replace('FIRST_VALUE(', 'FIRST(')}) "
    sql += dataset.views["attempts"]

    # Newest first, so the top row is the last attempt whether or not it still runs. The
    # Iris dashboard filters backends by peer id and reserves `local` for its own, which
    # is the hub finelog leaves unlabeled.
    assert database.execute(sql).fetchall() == [
        (at - 2 * hour, "marin", "/marin/hero-run-coord-2/train", 3_600.0, "local"),
        (at - 6 * hour, "cw-a", "/marin/hero-run-coord/train", 7_200.0, "cw-a"),
    ]


def test_training_moe_health_queries_show_routing_signals():
    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE "levanter.metrics"(
            run_id VARCHAR, cluster VARCHAR, job_id VARCHAR, execution_uid VARCHAR,
            process_index VARCHAR, name VARCHAR, value DOUBLE, step BIGINT,
            timestamp_ms BIGINT, seq BIGINT
        )
        """
    )
    at = int(datetime(2026, 8, 21, 12, tzinfo=UTC).timestamp() * 1000)
    database.executemany(
        "INSERT INTO \"levanter.metrics\" VALUES ('hero-run', 'cw-a', NULL, 'attempt', '0', ?, ?, 1, ?, 1)",
        [
            ("moe_drop_fraction", 0.04, at),
            ("moe_sender_drop_fraction", 0.03, at),
            ("moe_receiver_drop_fraction", 0.02, at),
            ("train_router_routing_entropy_mean", 5.93, at),
            ("train_router_bias_max", 390.0, at),
            ("train_router_bias_min", -380.0, at),
            ("train_router_margin_max", 25.0, at),
            ("train_router_margin_min", -31.0, at),
            ("params_norm_total", 4800.0, at),
            ("params_norm_stacked_blocks_stacked_mlp_router_bias", 200.0, at),
        ],
    )
    dataset = training_overview_dataset("hero-run", at - 3_600_000, at + 3_600_000, 60_000)

    def query(view: str) -> list[tuple]:
        sql = f"WITH training_rows AS ({dataset.sources[0].sql}) {dataset.views[view]}"
        return database.execute(sql).fetchall()

    assert query("token_drops") == [(at, 0.04, 0.03, 0.02, 0.07)]
    assert query("router_health") == [(at, 5.93, 390.0, -380.0, 25.0, -31.0, 5.92, 400.0, -400.0)]
    assert query("parameter_norms") == [(at, 4800.0, 200.0)]


UTILIZATION = DASHBOARDS / "utilization.json"
# Two fleet queries: GPUs by node and TPU VMs. The bridge's cache only shares byte-identical SQL,
# so a later edit to one copy of a shared query would add a hub scan per load.
UTILIZATION_MAX_DISTINCT_SQL = 2


def _finelog_sql(panel: dict) -> list[str]:
    """The SQL of every target in ``panel`` that queries finelog through the bridge.

    A finelog datasource's URL already names its cluster
    (provisioning/datasources/finelog.yaml), so its targets address ``/query``.
    """
    sql = []
    for target in panel.get("targets") or []:
        # A mixed panel names each target's datasource; otherwise the panel's applies.
        datasource = target.get("datasource") or panel.get("datasource") or {}
        if not str(datasource.get("uid", "")).startswith("finelog-"):
            continue
        assert target.get("url") == "/query", f"{panel.get('title')}: {target.get('url')}"
        sql += _target_sql(target)
    return sql


def test_the_utilization_dashboard_bounds_its_load_on_the_hub():
    """Every signed-in viewer's load reaches the hub, and local/compose.yaml loads the same file
    against it live: no auto-refresh, a short default range, and every query bounded by the range."""
    dashboard = json.loads(UTILIZATION.read_text())

    assert dashboard.get("refresh", "") == ""
    assert dashboard["time"] == {"from": "now-15m", "to": "now"}
    queries = [sql for panel in _all_panels(dashboard) for sql in _finelog_sql(panel)]
    assert queries
    assert len(set(queries)) <= UTILIZATION_MAX_DISTINCT_SQL
    # A hub-backed dropdown would run on every load, outside the bounds below.
    assert not [v for v in dashboard.get("templating", {}).get("list", []) if v.get("type") == "query"]
    for sql in queries:
        assert "{{from}}" in sql and "{{to}}" in sql, sql
        # A quoted '${var}' breaks or rewrites the query on a value with a quote; use ${var:sqlstring}.
        assert "'${" not in sql, sql


def test_home_opens_the_utilization_dashboard_on_its_own_short_range():
    """Home defaults to a wider range than the utilization dashboard's queries can scan in time,
    so its link must not carry Home's range or variables across."""
    home = json.loads((DASHBOARDS / "home.json").read_text())
    links = [link for link in home["links"] if link.get("url") == "/d/marin-utilization"]

    assert len(links) == 1
    assert links[0]["keepTime"] is False
    assert links[0]["includeVars"] is False


def test_node_details_opens_on_the_nodes_jobs_served_by_the_bounded_route():
    """Node details leads with what ran on the node, open by default, ahead of its hardware panels.
    Every load and minute refresh then fetches the job dataset, so its panels must use only the
    bounded /v1/node/jobs route."""
    panels = json.loads((DASHBOARDS / "nodes.json").read_text())["panels"]
    rows = [index for index, panel in enumerate(panels) if panel["type"] == "row"]

    assert [panels[index]["title"] for index in rows] == ["Jobs on this node", "Node hardware"]
    assert rows[0] == 0 and all(panels[index]["collapsed"] is False for index in rows)
    job_panels = panels[rows[0] + 1 : rows[1]]
    assert len(job_panels) == 4
    assert {target["url"] for panel in job_panels for target in panel["targets"]} == {"/v1/node/jobs"}
