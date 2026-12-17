# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests over the provisioning tree: the alerting YAML parses with resolvable
datasource UIDs and refIds, every rule's query URL answers on the bridge, and
dashboard datasources exist. These files only otherwise fail inside a deployed
Grafana, which is the most expensive place to find out."""

import ast
import json
import os
import re
import shutil
import subprocess
from datetime import UTC, datetime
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
from fleet_allocated_observability import GENERATIONS, fleet_allocated_dataset
from github_source import GithubSource
from iris_source import PeerPreemptibleCapacity
from k8s_source import K8sFleet
from relay_health import RelaySenderStatus
from segment_backlog import TableStorageStats, table_segment_rows
from server import create_app
from starlette.testclient import TestClient
from training_observability import training_overview_dataset
from wandb_source import WANDB_GRAPHQL_URL, WandbSource

ROOT = Path(__file__).resolve().parent.parent
ALERTING = ROOT / "provisioning" / "alerting"
DASHBOARDS = ROOT / "dashboards"
PROMTOOL_CASES = Path(__file__).resolve().parent / "storage_rules_promtool.yaml"
PROMTOOL_IMAGE = "prom/prometheus:v3.17.0@sha256:a6f2ddb4d32d78318cb4b13444db5bc15121785be19b74599ae1067a9a20761c"

EXPRESSION_UID = "__expr__"
# Grafana's built-in fan-out datasource: the panel's targets each name a real one.
MIXED_DATASOURCE = "-- Mixed --"
VALID_SEVERITIES = {"critical", "warning"}
CHECKPOINT_ALERT_UID = "iris-controller-checkpoint-failed"
CHECKPOINT_METRIC = "iris_controller_checkpoint_upload_success"
# The CoreWeave Prometheus API. Its rules send PromQL, not bridge URLs.
COREWEAVE_OBSERVE_UID = "coreweave-observe"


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


def _panel_sql(dashboard: dict) -> list[str]:
    """Every SQL string a dashboard sends, panels and template variables alike."""
    queries = [target for panel in _all_panels(dashboard) for target in panel.get("targets", [])]
    for variable in dashboard.get("templating", {}).get("list", []):
        query = variable.get("query")
        if isinstance(query, dict) and query.get("queryType") == "infinity":
            queries.append(query["infinityQuery"])
    return [
        param["value"]
        for query in queries
        for param in query.get("url_options", {}).get("params", [])
        if param["key"] == "sql"
    ]


def _create_levanter_stream_view(database: duckdb.DuckDBPyConnection) -> None:
    database.execute('CREATE VIEW "levanter.metrics" AS SELECT * FROM telemetry_v1')


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _datasources() -> dict[str, str]:
    """Provisioned datasource uid -> bridge base path (from its loopback URL)."""
    uids = {}
    for path in (ROOT / "provisioning" / "datasources").glob("*.yaml"):
        for datasource in _load(path)["datasources"]:
            uids[datasource["uid"]] = urlsplit(datasource["url"]).path
    return uids


def _manifest_item(kind: str) -> dict:
    (item,) = [item for item in _load(ROOT / "k8s" / "cw-us-east-02a.yaml")["items"] if item["kind"] == kind]
    return item


def test_egress_allowlist_admits_each_upstream_host():
    """Cilium blocks a host that is not on the list, so a new upstream must be added there too."""
    egress = _manifest_item("CiliumNetworkPolicy")["spec"]["egress"]
    https_names = {match["matchName"] for rule in egress for match in rule.get("toFQDNs", [])}
    dns_names = {
        match["matchName"]
        for rule in egress
        for port in rule.get("toPorts", [])
        for match in port.get("rules", {}).get("dns", [])
        if "matchName" in match
    }
    (container,) = _manifest_item("Deployment")["spec"]["template"]["spec"]["containers"]
    env = {variable["name"]: variable.get("value") for variable in container["env"]}
    (observe,) = _load(ROOT / "provisioning" / "datasources" / "coreweave-observe.yaml")["datasources"]
    upstreams = {urlsplit(cluster.api_server).hostname for cluster in K8S_CLUSTERS} | {
        urlsplit(env["MARIN_IRIS_URL"]).hostname,
        urlsplit(observe["url"]).hostname,
        urlsplit(WANDB_GRAPHQL_URL).hostname,
        urlsplit(env["GF_AUTH_JWT_JWK_SET_URL"]).hostname,
        "slack.com",  # the native Slack contact points
    }

    assert upstreams <= https_names
    assert dns_names == https_names


def test_ingress_routes_the_public_host_through_the_cloudflare_allowlist_to_grafana():
    """Each name in the Ingress must resolve in this manifest; Traefik reports a bad one only at request time."""
    ingress = _manifest_item("Ingress")
    middleware = _manifest_item("Middleware")["metadata"]
    service = _manifest_item("Service")
    (container,) = _manifest_item("Deployment")["spec"]["template"]["spec"]["containers"]
    env = {variable["name"]: variable.get("value") for variable in container["env"]}
    (rule,) = ingress["spec"]["rules"]
    (path,) = rule["http"]["paths"]
    (tls,) = ingress["spec"]["tls"]

    assert ingress["metadata"]["annotations"]["traefik.ingress.kubernetes.io/router.middlewares"] == (
        f"{middleware['namespace']}-{middleware['name']}@kubernetescrd"
    )
    assert path["backend"]["service"]["name"] == service["metadata"]["name"]
    assert path["backend"]["service"]["port"]["name"] in {port["name"] for port in service["spec"]["ports"]}
    assert rule["host"] == urlsplit(env["GF_SERVER_ROOT_URL"]).hostname
    assert tls["hosts"] == [rule["host"]]


def test_cloudflare_allowlist_matches_the_iris_hub_list():
    """Cloudflare publishes one list of edge ranges, so the Grafana and Iris hub allowlists must not drift."""
    source = (ROOT.parent / "control-plane" / "iris_hub.py").read_text()
    (assignment,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "CLOUDFLARE_IP_RANGES"
    ]

    sources = _manifest_item("Middleware")["spec"]["ipAllowList"]["sourceRange"]
    assert sources == list(ast.literal_eval(assignment.value))


def test_image_build_starts_for_each_file_that_the_image_copies():
    """A merge that changes an image input without a matching push path gives no new image."""
    workflow = _load(ROOT.parents[1] / ".github" / "workflows" / "ops-docker-images.yaml")
    paths = workflow[True]["push"]["paths"]  # YAML 1.1 reads the key `on` as True.
    sources = [
        source
        for line in (ROOT / "Dockerfile").read_text().splitlines()
        if line.startswith("COPY ") and "--from=" not in line
        for source in line.split()[1:-1]
    ]
    for source in sources:
        path = f"infra/grafana/{source}"
        assert path in paths or any(
            pattern.endswith("/**") and f"{path}/".startswith(pattern[:-2]) for pattern in paths
        ), source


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
            "iris-preemptible-capacity-high",
            "node-runtime-filesystem-full",
            CHECKPOINT_ALERT_UID,
        }
        expected_no_data = "OK" if no_data_ok else "Alerting"
        assert rule["noDataState"] == expected_no_data, rule["uid"]
        # A CoreWeave API failure must give one TelemetryMissing warning, not a false quota alert.
        quota_rule = rule["uid"].startswith("coreweave-storage-") and rule["uid"] != "coreweave-storage-telemetry-stale"
        expected_error = "KeepLast" if quota_rule else "Alerting"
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

    def peer_preemptible_capacity(self) -> list[PeerPreemptibleCapacity]:
        return [
            PeerPreemptibleCapacity(
                cluster="cw-a",
                chip_type="gb200",
                idle=1,
                batch=2,
                scavenger=1,
                total=8,
                alert_capacity_percent=50.0,
            )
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
        return pa.table({})

    def relay_status(self) -> tuple[RelaySenderStatus, ...]:
        return ()

    def table_segments(self) -> tuple[TableStorageStats, ...]:
        return (TableStorageStats("log", 40, (28, 12), row_count=9, byte_size=4096),)


class _UnavailableFinelog(_FakeFinelog):
    def query(self, sql: str, *, max_rows: int) -> pa.Table:
        raise FinelogUnavailableError("unavailable")


def _bridge_client(finelog_source: _FakeFinelog) -> TestClient:
    iris_sources = {name: _FakeIris(name) for name in ("marin",)}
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
            if node["datasourceUid"] in {EXPRESSION_UID, COREWEAVE_OBSERVE_UID}:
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
            if node["datasourceUid"] in {EXPRESSION_UID, COREWEAVE_OBSERVE_UID}:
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


def test_coreweave_storage_alert_routes():
    capacity = next(rule for rule in _rules() if rule["uid"] == "coreweave-storage-capacity")
    capacity_route = _route_for(capacity)
    assert capacity_route["receiver"] == "ops-critical"
    assert not capacity_route.get("mute_time_intervals")

    missing = next(rule for rule in _rules() if rule["uid"] == "coreweave-storage-telemetry-stale")
    missing_route = _route_for(missing)
    assert missing_route["receiver"] == "ops-slack"
    assert not missing_route.get("mute_time_intervals")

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


def test_storage_telemetry_alert_finds_each_zone_that_the_quota_alerts_cannot_divide():
    """A zone with usage but no quota gives the quota alerts no data, and their NoData state is OK."""
    rules = {rule["uid"]: rule for rule in _rules()}

    def expr(uid: str) -> str:
        return " ".join(rules[uid]["data"][0]["model"]["expr"].split())

    quota = expr("coreweave-storage-capacity").split(" / ", 1)[1]
    for uid in ("coreweave-storage-growth", "coreweave-storage-headroom"):
        assert f"/ {quota}" in expr(uid), uid
    usage_zones = 'count by (zone, storage_class) (billing:object_storage_used_bytes:total{storage_class="STANDARD"})'
    assert f"{usage_zones} unless on (zone, storage_class) {quota}" in expr("coreweave-storage-telemetry-stale")


def _storage_rules_as_prometheus_alerts() -> dict:
    """Each coreweave-storage rule as a Prometheus alert: query A with the threshold of C."""
    (group,) = [group for group in _load(ALERTING / "rules.yaml")["groups"] if group["name"] == "coreweave-storage"]
    operators = {"gt": ">", "gte": ">="}
    alerts = []
    for rule in group["rules"]:
        models = {node["refId"]: node["model"] for node in rule["data"]}
        assert rule["condition"] == "C" and models["C"]["expression"] == "A", rule["uid"]
        (condition,) = models["C"]["conditions"]
        evaluator = condition["evaluator"]
        expr = f"({models['A']['expr']}) {operators[evaluator['type']]} {evaluator['params'][0]}"
        alerts.append({"alert": rule["title"], "expr": expr, "for": rule["for"]})
    return {"groups": [{"name": group["name"], "rules": alerts}]}


@pytest.mark.docker
def test_storage_rules_fire_on_promtool_series(tmp_path: Path):
    """Each storage rule fires only on the zone series that storage_rules_promtool.yaml expects."""
    (tmp_path / "rules.yaml").write_text(yaml.safe_dump(_storage_rules_as_prometheus_alerts(), sort_keys=False))
    shutil.copy(PROMTOOL_CASES, tmp_path / "test.yaml")
    command = ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "--volume", f"{tmp_path}:/work"]
    command += ["--workdir", "/work", "--entrypoint", "promtool", PROMTOOL_IMAGE, "test", "rules", "test.yaml"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_each_contact_point_posts_one_slack_message_with_the_environment_token():
    """A second receiver would post a duplicate message, and a literal token would be a committed secret."""
    points = {point["name"]: point for point in _load(ALERTING / "contact-points.yaml")["contactPoints"]}
    for name in ("ops-critical", "ops-slack"):
        (receiver,) = points[name]["receivers"]
        assert receiver["type"] == "slack"
        assert receiver["settings"]["token"] == "$SLACK_ALERTS_BOT_TOKEN"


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


def test_table_segments_panel_selects_the_columns_the_bridge_serves():
    (panel,) = [
        panel
        for panel in _all_panels(_stitched_dashboards()["clusters.json"])
        if any(target.get("url") == "/table_segments" for target in panel.get("targets", []))
    ]
    selectors = {column["selector"] for column in panel["targets"][0]["columns"]}
    (row,) = table_segment_rows([TableStorageStats("log", 40, (28, 12), row_count=9, byte_size=4096)])
    assert selectors == set(row)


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


def test_storage_dashboard_plots_the_ratio_that_the_quota_alert_evaluates():
    dashboard = _stitched_dashboards()["storage.json"]
    panels = {panel["title"]: panel for panel in _all_panels(dashboard)}
    for panel in panels.values():
        assert panel["datasource"]["uid"] == COREWEAVE_OBSERVE_UID
        assert {target["datasource"]["uid"] for target in panel["targets"]} == {COREWEAVE_OBSERVE_UID}

    (quota_target,) = panels["CoreWeave zone quota usage"]["targets"]
    capacity = next(rule for rule in _rules() if rule["uid"] == "coreweave-storage-capacity")
    alert_expr = capacity["data"][0]["model"]["expr"]
    assert " ".join(quota_target["expr"].split()) == " ".join(alert_expr.split())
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
FLEET_ALLOCATED_URL = "/v1/fleet/allocated"


def _route_targets(dashboard: dict, url: str) -> list[tuple[dict, dict[str, str]]]:
    """Each panel addressing ``url``, with its target's query parameters."""
    return [
        (panel, {param["key"]: param["value"] for param in target["url_options"]["params"]})
        for panel in _all_panels(dashboard)
        for target in panel.get("targets") or []
        if target.get("url") == url
    ]


def test_fleet_utilization_uses_allocated_route_without_auto_refresh():
    dashboard = json.loads(UTILIZATION.read_text())

    assert dashboard.get("refresh", "") == ""
    assert not [v for v in dashboard["templating"]["list"] if v.get("type") == "query"]
    finelog_urls = {
        target.get("url")
        for panel in _all_panels(dashboard)
        for target in panel.get("targets") or []
        if str((target.get("datasource") or panel.get("datasource") or {}).get("uid", "")).startswith("finelog-")
    }
    assert finelog_urls == {FLEET_ALLOCATED_URL}


def test_fleet_utilization_panels_show_every_cluster_and_chip_type():
    views = fleet_allocated_dataset(("marin",), GENERATIONS, 0, 60_000, 60_000).views
    targets = _route_targets(json.loads(UTILIZATION.read_text()), FLEET_ALLOCATED_URL)
    configured = {cluster.name for cluster in CLUSTERS} | {cluster.name for cluster in K8S_CLUSTERS}

    assert targets
    for panel, params in targets:
        assert params["from"] == "${__from}" and params["to"] == "${__to}", panel["title"]
        assert params["view"] in views, panel["title"]
        # No dropdowns: every panel draws one row per cluster and chip type the bridge knows.
        assert set(params["clusters"].split(",")) == configured, panel["title"]
        assert params["generations"].split(",") == list(GENERATIONS), panel["title"]
        assert params["bucket_ms"] == "${__interval_ms}" and panel.get("maxDataPoints"), panel["title"]
