# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the CoreWeave control-plane, OpenBao, and Cloudflare Access stack."""

import http.server
import json
import os
import re
import stat
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pulumi
import pulumi_kubernetes as k8s
import pytest
from cert_issuers import (  # pyrefly: ignore[missing-import]
    CERT_MANAGER_CONTROLLER_SA,
    CERT_MANAGER_DNS01_SA,
    CLOUDFLARE_DNS01_SECRET_NAME,
    GRAFANA_PKI_SERVICE_ACCOUNT,
    LETSENCRYPT_DNS01_PROD_ISSUER,
    OPENBAO_POSTGRES_CLIENT_ISSUER,
    CertIssuersStack,
    CertIssuersStackArgs,
)
from cloudflare_access import (  # pyrefly: ignore[missing-import]
    IRIS_PUBLIC_HOST,
    CloudflareAccessArgs,
    CloudflareControlPlaneAccess,
)
from iac.config import load_iris_config
from iris_hub import (  # pyrefly: ignore[missing-import]
    IRIS_HUB_CLOUDFLARE_MIDDLEWARE_NAME,
    IRIS_HUB_CONFIGMAP_NAME,
    IRIS_HUB_DEPLOYMENT_NAME,
    IRIS_HUB_INGRESS_NAME,
    IRIS_HUB_SERVICE_ACCOUNT,
    IRIS_HUB_SERVICE_NAME,
    IRIS_HUB_STATE_PVC_NAME,
    IRIS_HUB_STATIC_SECRETS,
    IRIS_HUB_TLS_SECRET_NAME,
    IRIS_HUB_VAULT_AUTH_NAME,
    IRIS_HUB_VAULT_ROLE,
    IrisHubStack,
    IrisHubStackArgs,
    serialize_iris_hub_config,
)
from openbao import (  # pyrefly: ignore[missing-import]
    COREWEAVE_SPOKE_IP_RANGES,
    OPENBAO_ACTIVE_SERVICE_URL,
    OPENBAO_API_TLS_CERTIFICATE_NAME,
    OPENBAO_API_TLS_SECRET_NAME,
    OPENBAO_BACKUP_CW_OIDC_ROLE,
    OPENBAO_BACKUP_SERVICE_ACCOUNT,
    OPENBAO_CW_SPOKES_MIDDLEWARE_NAME,
    OpenBaoPublicRoutes,
    build_default_vault_connection_manifest,
    build_openbao_api_ingress_route_manifest,
    build_openbao_helm_values,
    build_openbao_spokes_ipallowlist_middleware_manifest,
    build_raft_backup_cronjob_manifest,
    build_vso_helm_values,
)
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks
from pulumi.runtime.rpc import is_rpc_secret, unwrap_rpc_secret
from substrate import (  # pyrefly: ignore[missing-import]
    ACME_HTTP01_SOLVER_PORT,
    CERT_MANAGER_NAMESPACE,
    CNPG_WEBHOOK_PORT,
    CONTROL_PLANE_LABEL_KEY,
    CONTROL_PLANE_LABEL_VALUE,
    CONTROL_PLANE_NAMESPACES,
    DNS_PORT,
    FINELOG_HUB_NAMESPACE,
    FINELOG_HUB_PORT,
    GRAFANA_NAMESPACE,
    GRAFANA_PORT,
    HTTPS_PORT,
    IRIS_HUB_NAMESPACE,
    IRIS_HUB_PORT,
    K8S_API_PORT,
    K8S_NAMESPACE_NAME_LABEL,
    KUEUE_NODE_LABEL_KEY,
    LOOM_NAMESPACE,
    LOOM_PORT,
    MARINA_HOURLY_APP,
    MARINA_NAMESPACE,
    MARINA_PORT,
    MARINA_PUBLIC_APPLETS_APP,
    MARINA_WEB_APP,
    OPENBAO_API_PORT,
    OPENBAO_NAMESPACE,
    OPENBAO_RAFT_PORT,
    POSTGRES_NAMESPACE,
    POSTGRES_PORT,
    SYSTEM_CRITICAL_LABEL_KEY,
    ControlPlaneNodePoolSpec,
    build_control_plane_namespace_manifest,
    build_control_plane_network_policies,
    build_control_plane_nodepool_manifest,
)


def _allowed_ingress_sources_by_port(policies: list[dict[str, Any]]) -> dict[int, set[str]]:
    by_port: dict[int, set[str]] = {}
    for policy in policies:
        for rule in policy["spec"].get("ingress", []):
            namespaces = {
                peer["namespaceSelector"]["matchLabels"][K8S_NAMESPACE_NAME_LABEL]
                for peer in rule.get("from", [])
                if "namespaceSelector" in peer
            }
            for port_entry in rule.get("ports", []):
                by_port.setdefault(port_entry["port"], set()).update(namespaces)
    return by_port


def _ingress_peers_from_namespace(policies: list[dict[str, Any]], namespace: str) -> list[dict[str, Any]]:
    return [
        peer
        for policy in policies
        for rule in policy["spec"].get("ingress", [])
        for peer in rule.get("from", [])
        if peer.get("namespaceSelector", {}).get("matchLabels", {}).get(K8S_NAMESPACE_NAME_LABEL) == namespace
    ]


def _allowed_egress_ports_by_namespace(egress_rules: list[dict[str, Any]]) -> dict[str, set[tuple[str, int]]]:
    by_ns: dict[str, set[tuple[str, int]]] = {}
    for rule in egress_rules:
        for peer in rule.get("to", []):
            if "namespaceSelector" in peer:
                target_ns = peer["namespaceSelector"]["matchLabels"][K8S_NAMESPACE_NAME_LABEL]
                for port in rule.get("ports", []):
                    by_ns.setdefault(target_ns, set()).add((port["protocol"], port["port"]))
    return by_ns


def _effective_egress_rules_for_pod(
    policies: list[dict[str, Any]],
    pod_labels: dict[str, str],
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    for policy in policies:
        spec = policy["spec"]
        if "Egress" not in spec.get("policyTypes", []):
            continue
        match_labels = spec["podSelector"].get("matchLabels", {})
        if all(pod_labels.get(k) == v for k, v in match_labels.items()):
            matched.extend(spec.get("egress", []))
    return matched


def _assert_public_https_egress_blocks_rfc1918(egress_rules: list[dict[str, Any]]) -> None:
    https_rules = [rule for rule in egress_rules if any("ipBlock" in peer for peer in rule.get("to", []))]
    assert len(https_rules) == 1
    assert https_rules[0]["ports"] == [{"protocol": "TCP", "port": HTTPS_PORT}]
    https_block = https_rules[0]["to"][0]["ipBlock"]
    assert https_block["cidr"] == "0.0.0.0/0"
    for rfc1918 in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16"):
        assert rfc1918 in https_block["except"]


class _RecordingMocks(Mocks):
    def __init__(self) -> None:
        self.resources: list[MockResourceArgs] = []

    def new_resource(self, args: MockResourceArgs) -> tuple[str | None, dict[Any, Any]]:
        self.resources.append(args)
        outputs = dict(args.inputs)
        if args.typ == "cloudflare:index/zeroTrustAccessServiceToken:ZeroTrustAccessServiceToken":
            outputs["clientId"] = f"cid-{args.name}"
            outputs["client_id"] = f"cid-{args.name}"
            outputs["clientSecret"] = f"csec-{args.name}"
            outputs["client_secret"] = f"csec-{args.name}"
        if args.typ == "cloudflare:index/zeroTrustAccessApplication:ZeroTrustAccessApplication":
            outputs["aud"] = f"aud-{args.name}"
        return f"{args.name}-id", outputs

    def call(self, args: MockCallArgs) -> tuple[dict[Any, Any], list[tuple[str, str]] | None]:
        return dict(args.args), []


def test_control_plane_nodepool_taints_and_excludes_kueue_label() -> None:
    manifest = build_control_plane_nodepool_manifest(
        ControlPlaneNodePoolSpec(
            name="cw-use02a-control-plane",
            instance_type="cd-gp-a192-genoa",
            min_nodes=3,
            max_nodes=3,
        )
    )
    spec = manifest["spec"]

    assert manifest["apiVersion"] == "compute.coreweave.com/v1alpha1"
    assert manifest["kind"] == "NodePool"
    assert spec["nodeLabels"][CONTROL_PLANE_LABEL_KEY] == CONTROL_PLANE_LABEL_VALUE
    assert spec["nodeLabels"][SYSTEM_CRITICAL_LABEL_KEY] == "true"
    assert KUEUE_NODE_LABEL_KEY not in spec["nodeLabels"]
    assert spec["nodeTaints"] == [
        {
            "key": CONTROL_PLANE_LABEL_KEY,
            "value": CONTROL_PLANE_LABEL_VALUE,
            "effect": "NoSchedule",
        }
    ]
    assert spec["autoscaling"] is False
    assert (spec["minNodes"], spec["maxNodes"], spec["targetNodes"]) == (3, 3, 3)


def test_control_plane_namespaces_labeled_and_default_denied() -> None:
    policies = build_control_plane_network_policies()
    assert set(policies.keys()) == set(CONTROL_PLANE_NAMESPACES)

    for ns in CONTROL_PLANE_NAMESPACES:
        ns_manifest = build_control_plane_namespace_manifest(ns)
        assert ns_manifest["metadata"]["labels"]["marin.oa.dev/plane"] == "control-plane"

        deny_policies = [p for p in policies[ns] if p["metadata"]["name"] == f"{ns}-default-deny"]
        assert len(deny_policies) == 1
        deny_spec = deny_policies[0]["spec"]
        assert deny_spec["podSelector"] == {}
        assert "Ingress" in deny_spec["policyTypes"]
        assert deny_spec["ingress"] == []


def test_openbao_network_policy_only_admits_the_iris_controller_from_the_spoke() -> None:
    auth = load_iris_config("cw-us-east-02a").auth
    assert auth is not None
    broker = auth.storage_credentials_broker
    assert broker is not None
    assert broker.openbao_addr == OPENBAO_ACTIVE_SERVICE_URL

    policies = build_control_plane_network_policies()[OPENBAO_NAMESPACE]
    by_port = _allowed_ingress_sources_by_port(policies)

    assert by_port[OPENBAO_API_PORT] == {
        "iris",
        "iris-hub",
        "finelog-hub",
        "loom",
        "grafana",
        "cert-manager",
        "postgres",
        "marina",
        "traefik",
        "openbao",
    }
    assert by_port[OPENBAO_RAFT_PORT] == {"openbao"}
    assert by_port[ACME_HTTP01_SOLVER_PORT] == {"traefik"}
    assert _ingress_peers_from_namespace(policies, "iris") == [
        {
            "namespaceSelector": {"matchLabels": {K8S_NAMESPACE_NAME_LABEL: "iris"}},
            "podSelector": {"matchLabels": {"app": "iris-controller"}},
        }
    ]


def test_iris_hub_and_finelog_hub_network_policies_scope_ingress() -> None:
    policies = build_control_plane_network_policies()

    iris_hub_sources = _allowed_ingress_sources_by_port(policies[IRIS_HUB_NAMESPACE])
    assert iris_hub_sources == {
        IRIS_HUB_PORT: {"traefik", "loom", "iris-hub", "marina"},
        ACME_HTTP01_SOLVER_PORT: {"traefik"},
    }
    assert "iris" not in iris_hub_sources[IRIS_HUB_PORT]

    finelog_hub_sources = _allowed_ingress_sources_by_port(policies[FINELOG_HUB_NAMESPACE])
    assert finelog_hub_sources == {
        FINELOG_HUB_PORT: {"traefik", "iris-hub", "finelog-hub", "grafana", "marina"},
        ACME_HTTP01_SOLVER_PORT: {"traefik"},
    }
    assert "iris" not in finelog_hub_sources[FINELOG_HUB_PORT]

    grafana_policies = policies[GRAFANA_NAMESPACE]
    grafana_deny = next(p for p in grafana_policies if p["metadata"]["name"] == "grafana-default-deny")
    assert set(grafana_deny["spec"]["policyTypes"]) == {"Ingress", "Egress"}
    assert grafana_deny["spec"]["egress"] == []

    grafana_sources = _allowed_ingress_sources_by_port(grafana_policies)
    assert grafana_sources == {
        GRAFANA_PORT: {"traefik"},
        ACME_HTTP01_SOLVER_PORT: {"traefik"},
    }
    assert "iris" not in grafana_sources[GRAFANA_PORT]

    # Cilium joins allow rules, so a Grafana egress rule here would cancel the DNS-name
    # and FQDN filters of the CiliumNetworkPolicy in infra/grafana/k8s/cw-us-east-02a.yaml.
    assert not any(policy["spec"].get("egress") for policy in grafana_policies)


def test_postgres_and_marina_network_policies_enforce_isolation() -> None:
    policies = build_control_plane_network_policies()

    pg_policies = policies[POSTGRES_NAMESPACE]
    pg_deny = next(p for p in pg_policies if p["metadata"]["name"] == "postgres-default-deny")
    assert set(pg_deny["spec"]["policyTypes"]) == {"Ingress", "Egress"}
    assert pg_deny["spec"]["egress"] == []
    assert not any(p["metadata"]["name"].endswith("-allow-acme-http01-solver") for p in pg_policies)

    pg_ingress = _allowed_ingress_sources_by_port(pg_policies)
    assert pg_ingress[POSTGRES_PORT] == {MARINA_NAMESPACE, GRAFANA_NAMESPACE, POSTGRES_NAMESPACE}
    assert LOOM_NAMESPACE not in pg_ingress[POSTGRES_PORT]
    assert "iris" not in pg_ingress[POSTGRES_PORT]
    assert "traefik" not in pg_ingress[POSTGRES_PORT]

    webhook_policy = next(p for p in pg_policies if p["metadata"]["name"] == "postgres-allow-cnpg-webhook")
    assert webhook_policy["spec"]["podSelector"] == {"matchLabels": {"app.kubernetes.io/name": "cloudnative-pg"}}
    assert webhook_policy["spec"]["ingress"] == [{"ports": [{"protocol": "TCP", "port": CNPG_WEBHOOK_PORT}]}]

    pg_egress = next(p for p in pg_policies if p["metadata"]["name"] == "postgres-allow-egress")["spec"]["egress"]
    assert {"to": [{"podSelector": {}}]} in pg_egress
    assert {"ports": [{"protocol": "TCP", "port": K8S_API_PORT}]} in pg_egress

    pg_ns_egress = _allowed_egress_ports_by_namespace(pg_egress)
    assert pg_ns_egress["kube-system"] == {("UDP", DNS_PORT), ("TCP", DNS_PORT)}
    assert pg_ns_egress[OPENBAO_NAMESPACE] == {("TCP", OPENBAO_API_PORT)}
    assert "iris" not in pg_ns_egress
    _assert_public_https_egress_blocks_rfc1918(pg_egress)

    marina_policies = policies[MARINA_NAMESPACE]
    marina_deny = next(p for p in marina_policies if p["metadata"]["name"] == "marina-default-deny")
    assert set(marina_deny["spec"]["policyTypes"]) == {"Ingress", "Egress"}
    assert marina_deny["spec"]["egress"] == []

    marina_ingress = _allowed_ingress_sources_by_port(marina_policies)
    assert marina_ingress == {
        MARINA_PORT: {"traefik", LOOM_NAMESPACE, IRIS_HUB_NAMESPACE},
        ACME_HTTP01_SOLVER_PORT: {"traefik"},
    }
    assert "iris" not in marina_ingress[MARINA_PORT]

    marina_web_egress = _effective_egress_rules_for_pod(marina_policies, {"app": MARINA_WEB_APP})
    marina_web_ns = _allowed_egress_ports_by_namespace(marina_web_egress)
    assert marina_web_ns == {
        "kube-system": {("UDP", DNS_PORT), ("TCP", DNS_PORT)},
        POSTGRES_NAMESPACE: {("TCP", POSTGRES_PORT)},
        OPENBAO_NAMESPACE: {("TCP", OPENBAO_API_PORT)},
        IRIS_HUB_NAMESPACE: {("TCP", IRIS_HUB_PORT)},
        FINELOG_HUB_NAMESPACE: {("TCP", FINELOG_HUB_PORT)},
    }
    _assert_public_https_egress_blocks_rfc1918(marina_web_egress)

    marina_hourly_egress = _effective_egress_rules_for_pod(marina_policies, {"app": MARINA_HOURLY_APP})
    marina_hourly_ns = _allowed_egress_ports_by_namespace(marina_hourly_egress)
    assert marina_hourly_ns == {
        "kube-system": {("UDP", DNS_PORT), ("TCP", DNS_PORT)},
        POSTGRES_NAMESPACE: {("TCP", POSTGRES_PORT)},
        OPENBAO_NAMESPACE: {("TCP", OPENBAO_API_PORT)},
        FINELOG_HUB_NAMESPACE: {("TCP", FINELOG_HUB_PORT)},
    }
    assert IRIS_HUB_NAMESPACE not in marina_hourly_ns
    _assert_public_https_egress_blocks_rfc1918(marina_hourly_egress)

    # Unauthenticated public applets never reach iris-hub or finelog-hub.
    public_applets_egress = _effective_egress_rules_for_pod(marina_policies, {"app": MARINA_PUBLIC_APPLETS_APP})
    public_applets_ns = _allowed_egress_ports_by_namespace(public_applets_egress)
    assert public_applets_ns == {
        "kube-system": {("UDP", DNS_PORT), ("TCP", DNS_PORT)},
        POSTGRES_NAMESPACE: {("TCP", POSTGRES_PORT)},
        OPENBAO_NAMESPACE: {("TCP", OPENBAO_API_PORT)},
    }
    assert IRIS_HUB_NAMESPACE not in public_applets_ns
    assert FINELOG_HUB_NAMESPACE not in public_applets_ns
    _assert_public_https_egress_blocks_rfc1918(public_applets_egress)

    # Hub ingress rules also restrict marina peers by pod label (defense-in-depth).
    assert _ingress_peers_from_namespace(policies[IRIS_HUB_NAMESPACE], MARINA_NAMESPACE) == [
        {
            "namespaceSelector": {"matchLabels": {K8S_NAMESPACE_NAME_LABEL: MARINA_NAMESPACE}},
            "podSelector": {"matchLabels": {"app": MARINA_WEB_APP}},
        }
    ]
    assert _ingress_peers_from_namespace(policies[FINELOG_HUB_NAMESPACE], MARINA_NAMESPACE) == [
        {
            "namespaceSelector": {"matchLabels": {K8S_NAMESPACE_NAME_LABEL: MARINA_NAMESPACE}},
            "podSelector": {"matchLabels": {"app": MARINA_WEB_APP}},
        },
        {
            "namespaceSelector": {"matchLabels": {K8S_NAMESPACE_NAME_LABEL: MARINA_NAMESPACE}},
            "podSelector": {"matchLabels": {"app": MARINA_HOURLY_APP}},
        },
    ]


def test_loom_network_policy_restricts_ingress_and_blocks_rfc1918_and_iris_egress() -> None:
    loom_policies = build_control_plane_network_policies()[LOOM_NAMESPACE]

    deny_policy = next(p for p in loom_policies if p["metadata"]["name"] == "loom-default-deny")
    assert set(deny_policy["spec"]["policyTypes"]) == {"Ingress", "Egress"}
    assert deny_policy["spec"]["egress"] == []

    ingress_sources = _allowed_ingress_sources_by_port(loom_policies)
    assert ingress_sources == {
        LOOM_PORT: {"traefik"},
        ACME_HTTP01_SOLVER_PORT: {"traefik"},
    }

    for ns, ns_policies in build_control_plane_network_policies().items():
        if ns == POSTGRES_NAMESPACE:
            continue
        acme_policy = next(p for p in ns_policies if p["metadata"]["name"] == f"{ns}-allow-acme-http01-solver")
        assert acme_policy["spec"]["podSelector"] == {"matchLabels": {"acme.cert-manager.io/http01-solver": "true"}}

    allow_policy = next(p for p in loom_policies if p["metadata"]["name"] == "loom-allow-ingress-egress")
    egress_rules = allow_policy["spec"]["egress"]

    ip_blocks = [peer["ipBlock"] for rule in egress_rules for peer in rule.get("to", []) if "ipBlock" in peer]
    assert len(ip_blocks) == 1
    assert ip_blocks[0]["cidr"] == "0.0.0.0/0"
    for rfc1918 in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"):
        assert rfc1918 in ip_blocks[0]["except"]

    ns_egress_ports = _allowed_egress_ports_by_namespace(egress_rules)
    assert ns_egress_ports["kube-system"] == {("UDP", DNS_PORT), ("TCP", DNS_PORT)}
    assert ns_egress_ports[OPENBAO_NAMESPACE] == {("TCP", OPENBAO_API_PORT)}
    assert POSTGRES_NAMESPACE not in ns_egress_ports
    assert "iris" not in ns_egress_ports


def test_openbao_helm_values_configure_ha_raft_on_control_plane_nodes() -> None:
    values = build_openbao_helm_values(replicas=3, storage_size="20Gi")
    server = values["server"]

    assert values["ui"]["enabled"] is True
    assert values["injector"]["enabled"] is False
    assert server["nodeSelector"] == {CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE}
    assert server["tolerations"] == [
        {
            "key": CONTROL_PLANE_LABEL_KEY,
            "operator": "Equal",
            "value": CONTROL_PLANE_LABEL_VALUE,
            "effect": "NoSchedule",
        }
    ]
    anti_affinity = server["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
    assert anti_affinity[0]["topologyKey"] == "kubernetes.io/hostname"

    ha = server["ha"]
    assert ha["enabled"] is True
    assert ha["replicas"] == 3
    assert ha["raft"]["enabled"] is True
    hcl = ha["raft"]["config"]
    assert "disable_mlock = true" in hcl
    assert "ui = true" in hcl
    for idx in range(3):
        assert f"http://openbao-{idx}.openbao-internal:8200" in hcl


_TRAEFIK_TOKEN_RE = re.compile(r"\s*(?:(\|\||&&|[()!])|([A-Za-z]+)\(`([^`]*)`\))")


def _eval_traefik_rule(rule: str, *, host: str, method: str, path: str) -> bool:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(rule):
        if rule[pos].isspace():
            pos += 1
            continue
        m = _TRAEFIK_TOKEN_RE.match(rule, pos)
        assert m is not None, f"failed to tokenize Traefik rule at {pos}: {rule[pos:]!r}"
        pos = m.end()
        if m.group(1) is not None:
            tokens.append(("OP", m.group(1)))
        else:
            tokens.append((m.group(2), m.group(3)))

    idx = 0

    def parse_or() -> bool:
        nonlocal idx
        val = parse_and()
        while idx < len(tokens) and tokens[idx] == ("OP", "||"):
            idx += 1
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        nonlocal idx
        val = parse_not()
        while idx < len(tokens) and tokens[idx] == ("OP", "&&"):
            idx += 1
            rhs = parse_not()
            val = val and rhs
        return val

    def parse_not() -> bool:
        nonlocal idx
        if idx < len(tokens) and tokens[idx] == ("OP", "!"):
            idx += 1
            return not parse_not()
        return parse_atom()

    def parse_atom() -> bool:
        nonlocal idx
        kind, value = tokens[idx]
        idx += 1
        if kind == "OP" and value == "(":
            val = parse_or()
            assert tokens[idx] == ("OP", ")"), f"expected ')' at token {idx}"
            idx += 1
            return val
        if kind == "Host":
            return host == value
        if kind == "Method":
            return method == value
        if kind == "Path":
            return path == value
        if kind == "PathPrefix":
            return path.startswith(value)
        if kind == "PathRegexp":
            return re.search(value, path) is not None
        raise AssertionError(f"unsupported Traefik matcher {kind!r}")

    result = parse_or()
    assert idx == len(tokens), f"unconsumed Traefik rule tokens: {tokens[idx:]}"
    return result


def _eval_ingress_route(
    manifest: dict[str, Any],
    *,
    host: str,
    method: str,
    path: str,
    from_cw_spoke: bool,
) -> bool:
    for route in manifest["spec"]["routes"]:
        if not _eval_traefik_rule(route["match"], host=host, method=method, path=path):
            continue
        mw_names = {m["name"] for m in route.get("middlewares", ())}
        if OPENBAO_CW_SPOKES_MIDDLEWARE_NAME in mw_names and not from_cw_spoke:
            continue
        return True
    return False


def test_openbao_ingress_vso_and_backup_cronjob_contracts() -> None:
    spokes_mw = build_openbao_spokes_ipallowlist_middleware_manifest()
    assert spokes_mw["metadata"]["name"] == OPENBAO_CW_SPOKES_MIDDLEWARE_NAME
    ip_cfg = spokes_mw["spec"]["ipAllowList"]
    assert ip_cfg["sourceRange"] == list(COREWEAVE_SPOKE_IP_RANGES)
    assert "10.0.0.0/8" not in ip_cfg["sourceRange"]
    assert "ipStrategy" not in ip_cfg

    api_route = build_openbao_api_ingress_route_manifest(ingress_class="traefik")
    assert api_route["spec"]["ingressClassName"] == "traefik"
    assert api_route["spec"]["entryPoints"] == ["websecure"]
    assert api_route["spec"]["tls"] == {"secretName": OPENBAO_API_TLS_SECRET_NAME}

    # Globally reachable, method-pinned machine/CLI endpoints.
    for method, path in (
        ("GET", "/v1/identity/oidc/.well-known/openid-configuration"),
        ("GET", "/v1/identity/oidc/.well-known/keys"),
        ("POST", "/v1/auth/oidc/oidc/auth_url"),
        ("GET", "/v1/auth/oidc/oidc/callback"),
        ("GET", "/v1/auth/token/lookup-self"),
        ("POST", "/v1/auth/token/renew-self"),
        ("PUT", "/v1/auth/token/renew-self"),
        ("POST", "/v1/auth/token/revoke-self"),
        ("GET", "/v1/identity/oidc/token/cw-human"),
        ("POST", "/v1/auth/iris-jwt-cw-us-east-02a/login"),
        ("POST", "/v1/auth/iris-jwt-cw-rno2a/login"),
        ("PUT", "/v1/auth/iris-jwt-cw-us-east-08a/login"),
        ("GET", "/v1/secret/data/tasks/users/alice@openathena.ai/hf"),
        ("POST", "/v1/secret/data/tasks/users/alice@openathena.ai/hf"),
        ("PUT", "/v1/secret/data/tasks/users/alice@openathena.ai/hf"),
        ("DELETE", "/v1/secret/data/tasks/users/alice@openathena.ai/hf"),
        ("GET", "/v1/secret/metadata/tasks/users/alice@openathena.ai/hf"),
        ("POST", "/v1/secret/metadata/tasks/users/alice@openathena.ai/hf"),
        ("DELETE", "/v1/secret/metadata/tasks/users/alice@openathena.ai/hf"),
        ("GET", "/v1/secret/data/tasks/teams/research/wandb"),
        ("GET", "/v1/sys/internal/ui/mounts/secret/tasks/users/alice@openathena.ai/hf"),
        ("GET", "/v1/sys/internal/ui/mounts/secret/tasks/teams/research/wandb"),
    ):
        assert _eval_ingress_route(
            api_route, host="openbao.oa.dev", method=method, path=path, from_cw_spoke=False
        ), f"expected global {method} {path} allowed"

    # Spoke-only endpoints: allowed from CoreWeave spoke CIDRs, rejected from public internet.
    for method, path in (
        ("GET", "/v1/sys/seal-status"),
        ("POST", "/v1/auth/k8s-cw-rno2a/login"),
        ("PUT", "/v1/auth/k8s-cw-us-east-08a/login"),
        ("GET", "/v1/identity/oidc/token/cw-iris-spoke"),
        ("GET", "/v1/identity/oidc/token/cw-finelog-spoke"),
        ("GET", "/v1/identity/oidc/token/cw-task-user"),
        ("GET", "/v1/secret/data/iris/spokes/cw-rno2a/signing-key"),
        ("GET", "/v1/secret/data/finelog/spokes/cw-rno2a/env"),
        ("GET", "/v1/secret/data/shared/principal-directory"),
    ):
        assert _eval_ingress_route(
            api_route, host="openbao.oa.dev", method=method, path=path, from_cw_spoke=True
        ), f"expected spoke {method} {path} allowed"
        assert not _eval_ingress_route(
            api_route, host="openbao.oa.dev", method=method, path=path, from_cw_spoke=False
        ), f"expected spoke-only {method} {path} blocked from public internet"

    # Blocked everywhere (even from CoreWeave spoke IPs): admin/UI/PKI/hub-only paths and wrong HTTP methods.
    for method, path in (
        ("GET", "/"),
        ("GET", "/ui/"),
        ("GET", "/ui/vault/auth"),
        ("GET", "/v1/sys/health"),
        ("POST", "/v1/sys/seal-status"),
        ("GET", "/v1/sys/policies/acl/operator-admin"),
        ("POST", "/v1/pki_pg_client/sign/grafana"),
        ("POST", "/v1/auth/kubernetes/login"),
        ("POST", "/v1/auth/github/login"),
        ("PUT", "/v1/auth/github/login"),
        ("POST", "/v1/auth/oidc/login"),
        ("POST", "/v1/auth/oidc/config"),
        ("GET", "/v1/auth/oidc/role/operator"),
        ("POST", "/v1/auth/k8s-cw-rno2a/config"),
        ("GET", "/v1/auth/k8s-cw-rno2a/login"),
        ("POST", "/v1/auth/iris-jwt-cw-rno2a/config"),
        ("GET", "/v1/auth/iris-jwt-cw-rno2a/login"),
        ("POST", "/v1/auth/token/create"),
        ("POST", "/v1/auth/token/create/iris-task"),
        ("GET", "/v1/cubbyhole/foo"),
        ("POST", "/v1/cubbyhole/foo"),
        ("POST", "/v1/transit/encrypt/iris-spoke-cw-rno2a-job-tokens"),
        ("POST", "/v1/transit/decrypt/iris-spoke-cw-rno2a-job-tokens"),
        ("POST", "/v1/secret/data/tasks/teams/research/wandb"),
        ("PUT", "/v1/secret/data/tasks/teams/research/wandb"),
        ("DELETE", "/v1/secret/data/tasks/teams/research/wandb"),
        ("LIST", "/v1/secret/metadata/tasks/users/alice@openathena.ai/"),
        ("LIST", "/v1/secret/metadata/tasks/teams/research/"),
        ("GET", "/v1/identity/oidc/key/coreweave"),
        ("GET", "/v1/identity/oidc/token/cw-iris-hub"),
        ("GET", "/v1/identity/oidc/token/cw-finelog-hub"),
        ("GET", "/v1/identity/oidc/token/cw-openbao-backup"),
        ("POST", "/v1/identity/oidc/token/cw-human"),
        ("GET", "/v1/secret/data/marin/pulumi"),
        ("GET", "/v1/secret/data/iris/hub/signing-key"),
        ("GET", "/v1/secret/data/iris/spokes/cw-us-east-02a/signing-key"),
        ("GET", "/v1/secret/data/finelog/spokes/cw-us-east-02a/env"),
        ("POST", "/v1/secret/data/iris/spokes/cw-rno2a/signing-key"),
        ("DELETE", "/v1/secret/data/shared/principal-directory"),
        ("GET", "/v1/secret/data/ci/main/deploy-token"),
        ("POST", "/v1/secret/data/ci/main/deploy-token"),
        ("GET", "/v1/secret/data/cert-manager/cloudflare-dns"),
    ):
        assert not _eval_ingress_route(
            api_route, host="openbao.oa.dev", method=method, path=path, from_cw_spoke=True
        ), f"expected {method} {path} blocked"

    vso_values = build_vso_helm_values()
    assert vso_values["controller"]["nodeSelector"] == {CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE}
    assert vso_values["defaultVaultConnection"]["enabled"] is False
    allowed_namespaces = vso_values["defaultAuthMethod"]["allowedNamespaces"]
    assert GRAFANA_NAMESPACE in allowed_namespaces
    assert CERT_MANAGER_NAMESPACE in allowed_namespaces
    assert POSTGRES_NAMESPACE in allowed_namespaces
    assert MARINA_NAMESPACE in allowed_namespaces

    vault_conn = build_default_vault_connection_manifest()
    assert vault_conn["apiVersion"] == "secrets.hashicorp.com/v1beta1"
    assert vault_conn["kind"] == "VaultConnection"
    assert vault_conn["spec"]["address"] == OPENBAO_ACTIVE_SERVICE_URL

    cronjob = build_raft_backup_cronjob_manifest(
        r2_endpoint="https://cwobject.com",
        snapshot_s3_uri="s3://marin-us-east-02a/openbao-snapshots/",
    )
    assert cronjob["spec"]["schedule"] == "0 */6 * * *"
    pod_spec = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert pod_spec["serviceAccountName"] == OPENBAO_BACKUP_SERVICE_ACCOUNT
    assert pod_spec["nodeSelector"] == {CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE}
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["runAsUser"] > 0

    # Stage 1: take-snapshot captures Raft snapshot and mints the OIDC JWT without mounting AWS creds.
    take_snapshot, mint_s3_creds = pod_spec["initContainers"]
    take_mounts = {m["name"] for m in take_snapshot["volumeMounts"]}
    assert take_mounts == {"snapshots", "oidc-token"}
    assert "bao operator raft snapshot save" in take_snapshot["command"][2]
    assert f"identity/oidc/token/{OPENBAO_BACKUP_CW_OIDC_ROLE}" in take_snapshot["command"][2]

    # Stage 2: mint-s3-creds exchanges the OIDC JWT for temporary S3 creds without seeing snapshots.
    mint_mounts = {m["name"] for m in mint_s3_creds["volumeMounts"]}
    assert mint_mounts == {"oidc-token", "aws-creds"}

    # Stage 3: upload-snapshot uses temporary WIF credentials file, with no static K8s Secret refs.
    upload_container = pod_spec["containers"][0]
    upload_env = {e["name"]: e for e in upload_container["env"]}
    assert upload_env["AWS_SHARED_CREDENTIALS_FILE"]["value"] == "/aws/credentials"
    assert all("valueFrom" not in env_entry for env_entry in upload_container["env"])
    upload_mounts = {m["name"] for m in upload_container["volumeMounts"]}
    assert upload_mounts == {"snapshots", "aws-creds"}
    assert "s3://marin-us-east-02a/openbao-snapshots/" in upload_container["command"][2]


def test_raft_backup_mint_s3_creds_script_exchanges_oidc_token(tmp_path: Path) -> None:
    """Execute the CronJob's mint-s3-creds script against a local OIDC exchange stub."""
    cronjob = build_raft_backup_cronjob_manifest(
        r2_endpoint="https://cwobject.com",
        snapshot_s3_uri="s3://marin-us-east-02a/openbao-snapshots/",
    )
    mint_container = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]["initContainers"][1]
    script = mint_container["command"][2]

    captured: dict[str, Any] = {}

    class _ExchangeHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            captured["path"] = self.path
            captured["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
            response = json.dumps(
                {
                    "credentials": {
                        "accessKeyId": "CW-TEMP-AKID",
                        "secretKey": "CW-TEMP-SECRET",
                        "sessionToken": "CW-TEMP-SESSION",
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _ExchangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        token_file = tmp_path / "token"
        token_file.write_text("eyJ.fake.oidc\n", encoding="utf-8")
        creds_file = tmp_path / "credentials"

        env = {
            **os.environ,
            "CW_OIDC_TOKEN_PATH": str(token_file),
            "CW_OIDC_EXCHANGE_URL": f"http://127.0.0.1:{server.server_port}/v1/cwobject/temporary-credentials/oidc",
            "CW_ORG_ID": "208261",
            "CW_CRED_TTL": "3600",
            "AWS_SHARED_CREDENTIALS_FILE": str(creds_file),
        }
        subprocess.run([sys.executable, "-c", script], env=env, check=True)
    finally:
        server.shutdown()
        server.server_close()

    assert captured["path"] == "/v1/cwobject/temporary-credentials/oidc"
    assert captured["body"] == {
        "oidcToken": "eyJ.fake.oidc",
        "orgId": "208261",
        "durationSeconds": 3600,
    }
    assert stat.S_IMODE(creds_file.stat().st_mode) == 0o600
    assert creds_file.read_text(encoding="utf-8") == (
        "[default]\n"
        "aws_access_key_id = CW-TEMP-AKID\n"
        "aws_secret_access_key = CW-TEMP-SECRET\n"
        "aws_session_token = CW-TEMP-SESSION\n"
    )


@pytest.mark.parametrize(
    ("enable_dns_cutover", "enable_grafana_cutover", "enable_marina_cutover"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, False),
        (True, True, True),
    ],
)
@pulumi.runtime.test
def test_cloudflare_access_gating_and_policy_isolation(
    enable_dns_cutover: bool,
    enable_grafana_cutover: bool,
    enable_marina_cutover: bool,
) -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    protected_resources: dict[str, bool | None] = {}

    def _record_protection(
        args: pulumi.ResourceTransformationArgs,
    ) -> pulumi.ResourceTransformationResult | None:
        protected_resources[args.name] = args.opts.protect
        return None

    component = CloudflareControlPlaneAccess(
        "cf",
        CloudflareAccessArgs(
            zone_id="zone-123",
            account_id="acct-456",
            traefik_target="control-plane.208261-marin-gpu.coreweave.app",
            iris_allowed_email_domain="openathena.ai",
            iris_allowed_emails=("contractor@example.org", "iris-only@example.org"),
            marina_allowed_emails=("contractor@example.org",),
            iris_allowed_idps=("idp-1", "idp-2"),
            enable_dns_cutover=enable_dns_cutover,
            enable_grafana_cutover=enable_grafana_cutover,
            enable_marina_cutover=enable_marina_cutover,
        ),
        opts=pulumi.ResourceOptions(transformations=[_record_protection]),
    )

    def _assert_graph(_: Any) -> None:
        dns_resources = [r for r in mocks.resources if r.typ == "cloudflare:index/dnsRecord:DnsRecord"]
        by_host = {r.inputs["name"]: r.inputs for r in dns_resources}
        expected_hosts: set[str] = set()
        if enable_dns_cutover:
            expected_hosts.update({"openbao.oa.dev", "iris.oa.dev", "finelog.oa.dev", "loom.oa.dev"})
        if enable_grafana_cutover:
            expected_hosts.add("grafana.oa.dev")
        expected_marina_dns_hosts = {
            "marina.oa.dev",
            "echo.oa.dev",
            "evaldash.oa.dev",
            "applets.marina.oa.dev",
            "filer.marina.oa.dev",
            "public.applets.marina.oa.dev",
            "atlas.oa.dev",
        }
        if enable_marina_cutover:
            expected_hosts.update(expected_marina_dns_hosts)
        assert set(by_host.keys()) == expected_hosts
        for dns_res in dns_resources:
            assert protected_resources[dns_res.name] is True
            assert dns_res.inputs["type"] == "CNAME"
            assert dns_res.inputs["content"] == "control-plane.208261-marin-gpu.coreweave.app"
        if enable_dns_cutover:
            assert by_host["openbao.oa.dev"]["proxied"] is False
            assert by_host["iris.oa.dev"]["proxied"] is True
            assert by_host["finelog.oa.dev"]["proxied"] is False
            assert by_host["loom.oa.dev"]["proxied"] is False
        if enable_grafana_cutover:
            assert by_host["grafana.oa.dev"]["proxied"] is True
        if enable_marina_cutover:
            for host in expected_marina_dns_hosts:
                assert by_host[host]["proxied"] is True
                assert by_host[host]["ttl"] == 1

        token_resources = [
            r
            for r in mocks.resources
            if r.typ == "cloudflare:index/zeroTrustAccessServiceToken:ZeroTrustAccessServiceToken"
        ]
        assert {r.inputs["name"] for r in token_resources} == {
            "iris-grafana",
            "iris-marina",
            "marina-loom",
        }

        apps = {
            r.inputs["domain"]: r.inputs
            for r in mocks.resources
            if r.typ == "cloudflare:index/zeroTrustAccessApplication:ZeroTrustAccessApplication"
        }
        expected_marina_auth_hosts = (
            "marina.oa.dev",
            "applets.marina.oa.dev",
            "echo.oa.dev",
            "evaldash.oa.dev",
            "filer.marina.oa.dev",
        )
        expected_marina_public_only_hosts = (
            "public.applets.marina.oa.dev",
            "atlas.oa.dev",
        )
        assert set(apps.keys()) == {"iris.oa.dev", "grafana.oa.dev", "marina.oa.dev"}
        for public_host in expected_marina_public_only_hosts:
            assert public_host not in apps

        # Iris attaches, in order, a domain-only policy, an external-collaborator policy
        # (secret emails), and a policy with only Iris service tokens (never Marina tokens).
        assert apps["iris.oa.dev"]["sessionDuration"] == "24h"
        assert apps["iris.oa.dev"]["enableBindingCookie"] is False
        reusable_policies = {
            r.name: r.inputs
            for r in mocks.resources
            if r.typ == "cloudflare:index/zeroTrustAccessPolicy:ZeroTrustAccessPolicy"
        }
        assert [(p["id"], p["precedence"]) for p in apps["iris.oa.dev"]["policies"]] == [
            ("access-policy-iris-humans-id", 1),
            ("access-policy-iris-external-id", 2),
            ("access-policy-iris-service-id", 3),
        ]
        humans_policy = reusable_policies["access-policy-iris-humans"]
        assert humans_policy["name"] == "iris - Allow humans (openathena.ai)"
        assert humans_policy["includes"] == [{"emailDomain": {"domain": "openathena.ai"}}]
        external_policy = reusable_policies["access-policy-iris-external"]
        assert external_policy["decision"] == "allow"
        assert is_rpc_secret(external_policy["includes"])
        assert {inc["email"]["email"] for inc in unwrap_rpc_secret(external_policy["includes"])} == {
            "contractor@example.org",
            "iris-only@example.org",
        }
        service_policy = reusable_policies["access-policy-iris-service"]
        assert service_policy["decision"] == "non_identity"
        iris_token_ids = {inc["serviceToken"]["tokenId"] for inc in service_policy["includes"]}
        assert iris_token_ids == {
            "service-token-iris-grafana-id",
            "service-token-iris-marina-id",
        }

        # Marina covers all 5 authenticated hosts under one shared Access app (one `aud`),
        # excluding public unauthenticated applet hosts, and admits only Marina service tokens.
        marina_app = apps["marina.oa.dev"]
        assert marina_app["sessionDuration"] == "8h"
        assert marina_app["httpOnlyCookieAttribute"] is True
        assert marina_app["sameSiteCookieAttribute"] == "lax"
        assert marina_app["enableBindingCookie"] is False
        marina_destinations = marina_app["destinations"]
        assert len(marina_destinations) == len(expected_marina_auth_hosts)
        assert {(d["type"], d["uri"]) for d in marina_destinations} == {
            ("public", host) for host in expected_marina_auth_hosts
        }
        marina_dest_uris = {d["uri"] for d in marina_destinations}
        for public_host in expected_marina_public_only_hosts:
            assert public_host not in marina_dest_uris

        marina_raw_policies = marina_app["policies"]
        assert is_rpc_secret(marina_raw_policies)
        marina_policies = {p["name"]: p for p in unwrap_rpc_secret(marina_raw_policies)}
        assert marina_policies["Marina Human SSO"]["decision"] == "allow"
        marina_human_includes = marina_policies["Marina Human SSO"]["includes"]
        assert any(
            inc.get("emailDomain", inc.get("email_domain", {})).get("domain") == "openathena.ai"
            for inc in marina_human_includes
        )
        assert {inc["email"]["email"] for inc in marina_human_includes if "email" in inc} == {"contractor@example.org"}
        assert marina_policies["Marina Service Tokens"]["decision"] == "non_identity"
        marina_token_ids = {
            inc.get("serviceToken", inc.get("service_token", {})).get("tokenId")
            or inc.get("serviceToken", inc.get("service_token", {})).get("token_id")
            for inc in marina_policies["Marina Service Tokens"]["includes"]
        }
        assert marina_token_ids == {"service-token-marina-loom-id"}
        assert iris_token_ids.isdisjoint(marina_token_ids)

        # Grafana keeps domain-only SSO.
        assert apps["grafana.oa.dev"]["sessionDuration"] == "8h"
        assert apps["grafana.oa.dev"]["enableBindingCookie"] is False
        grafana_policies = apps["grafana.oa.dev"]["policies"]
        assert len(grafana_policies) == 1
        assert grafana_policies[0]["decision"] == "allow"
        grafana_includes = grafana_policies[0]["includes"]
        assert any(
            inc.get("emailDomain", inc.get("email_domain", {})).get("domain") == "openathena.ai"
            for inc in grafana_includes
        )
        assert len(grafana_includes) == 1

    all_secrets_flagged = pulumi.Output.all(
        *[secret_out.is_secret() for secret_out in component.service_token_client_secrets.values()]
    )

    def _assert_secrets(flags: list[bool]) -> None:
        assert all(flags), "All Cloudflare service token client_secret outputs must be Pulumi secrets"

    return pulumi.Output.all(
        component.iris_aud,
        component.grafana_aud,
        component.marina_aud,
        all_secrets_flagged.apply(_assert_secrets),
    ).apply(_assert_graph)


def test_cloudflare_access_args_rejects_empty_allowed_idps() -> None:
    with pytest.raises(ValueError, match="iris_allowed_idps"):
        CloudflareAccessArgs(
            zone_id="zone-123",
            account_id="acct-456",
            traefik_target="control-plane.208261-marin-gpu.coreweave.app",
            iris_allowed_idps=(),
        )


@pulumi.runtime.test
def test_iris_hub_stack_codifies_live_resources_and_protects_state_pvc() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    protected_resources: dict[str, bool | None] = {}

    def _record_protection(
        args: pulumi.ResourceTransformationArgs,
    ) -> pulumi.ResourceTransformationResult | None:
        protected_resources[args.name] = args.opts.protect
        return None

    k8s_provider = k8s.Provider("k8s-test", kubeconfig="", context="test")
    stack = IrisHubStack(
        "iris-hub",
        IrisHubStackArgs(
            ingress_class="traefik",
            cluster_issuer="letsencrypt-http01-prod",
        ),
        k8s_provider=k8s_provider,
        opts=pulumi.ResourceOptions(transformations=[_record_protection]),
    )

    def _assert_graph(_: Any) -> None:
        by_kind_and_name: dict[tuple[str, str], dict[str, Any]] = {}
        for resource in mocks.resources:
            metadata = resource.inputs.get("metadata") or {}
            kind = resource.inputs.get("kind") or resource.typ.rsplit(":", 1)[-1]
            if metadata.get("name"):
                by_kind_and_name[(kind, metadata["name"])] = resource.inputs

        assert ("ServiceAccount", IRIS_HUB_SERVICE_ACCOUNT) in by_kind_and_name
        assert (
            by_kind_and_name[("ServiceAccount", IRIS_HUB_SERVICE_ACCOUNT)]["metadata"]["namespace"] == IRIS_HUB_NAMESPACE
        )

        vault_auth = by_kind_and_name[("VaultAuth", IRIS_HUB_VAULT_AUTH_NAME)]
        assert vault_auth["spec"]["vaultConnectionRef"] == "openbao/default"
        assert vault_auth["spec"]["kubernetes"]["role"] == IRIS_HUB_VAULT_ROLE
        assert vault_auth["spec"]["kubernetes"]["serviceAccount"] == IRIS_HUB_SERVICE_ACCOUNT

        for spec in IRIS_HUB_STATIC_SECRETS:
            vss = by_kind_and_name[("VaultStaticSecret", spec.name)]
            assert vss["spec"]["vaultAuthRef"] == IRIS_HUB_VAULT_AUTH_NAME
            assert vss["spec"]["path"] == spec.path
            assert vss["spec"]["destination"] == {"create": True, "name": spec.name}

        pvc = by_kind_and_name[("PersistentVolumeClaim", IRIS_HUB_STATE_PVC_NAME)]
        assert pvc["spec"]["resources"]["requests"]["storage"] == "20Gi"
        assert pvc["spec"]["storageClassName"] == "shared-vast"
        assert protected_resources["iris-hub-state-pvc"] is True

        cm = by_kind_and_name[("ConfigMap", IRIS_HUB_CONFIGMAP_NAME)]
        parsed_config = json.loads(cm["data"]["config.json"])
        assert parsed_config["name"] == "marin"
        assert parsed_config["platform"]["coreweave"]["namespace"] == IRIS_HUB_NAMESPACE
        assert parsed_config["controller"]["coreweave"]["service_name"] == IRIS_HUB_SERVICE_NAME
        assert parsed_config["auth"]["signing_key"] == ["file:/run/rigging/secrets/IRIS_SIGNING_KEY"]
        assert cm["data"]["config.json"] == serialize_iris_hub_config()

        middleware = by_kind_and_name[("Middleware", IRIS_HUB_CLOUDFLARE_MIDDLEWARE_NAME)]
        assert len(middleware["spec"]["ipAllowList"]["sourceRange"]) > 0

        deploy = by_kind_and_name[("Deployment", IRIS_HUB_DEPLOYMENT_NAME)]
        pod_spec = deploy["spec"]["template"]["spec"]
        assert pod_spec["serviceAccountName"] == IRIS_HUB_SERVICE_ACCOUNT
        assert pod_spec["nodeSelector"][CONTROL_PLANE_LABEL_KEY] == CONTROL_PLANE_LABEL_VALUE
        assert pod_spec["tolerations"] == [
            {
                "key": CONTROL_PLANE_LABEL_KEY,
                "operator": "Equal",
                "value": CONTROL_PLANE_LABEL_VALUE,
                "effect": "NoSchedule",
            }
        ]
        volumes = {v["name"]: v for v in pod_spec["volumes"]}
        assert "emptyDir" in volumes["local-state"]
        projected_secret_names = {s["secret"]["name"] for s in volumes["rigging-secrets"]["projected"]["sources"]}
        assert projected_secret_names == {spec.name for spec in IRIS_HUB_STATIC_SECRETS}

        svc = by_kind_and_name[("Service", IRIS_HUB_SERVICE_NAME)]
        assert svc["spec"]["ports"][0]["port"] == IRIS_HUB_PORT

        ingress = by_kind_and_name[("Ingress", IRIS_HUB_INGRESS_NAME)]
        annotations = ingress["metadata"]["annotations"]
        assert annotations["cert-manager.io/cluster-issuer"] == "letsencrypt-http01-prod"
        assert (
            annotations["traefik.ingress.kubernetes.io/router.middlewares"]
            == f"{IRIS_HUB_NAMESPACE}-{IRIS_HUB_CLOUDFLARE_MIDDLEWARE_NAME}@kubernetescrd"
        )
        assert ingress["spec"]["tls"] == [{"hosts": [IRIS_PUBLIC_HOST], "secretName": IRIS_HUB_TLS_SECRET_NAME}]
        backend = ingress["spec"]["rules"][0]["http"]["paths"][0]["backend"]["service"]
        assert backend == {"name": IRIS_HUB_SERVICE_NAME, "port": {"number": IRIS_HUB_PORT}}

    return pulumi.Output.all(
        stack.service_account.id,
        stack.state_pvc.id,
        stack.deployment.id,
        stack.ingress.id,
    ).apply(_assert_graph)


def _recorded_resources_by_kind_and_name(mocks: _RecordingMocks) -> dict[tuple[str, str], dict[str, Any]]:
    by_kind_and_name: dict[tuple[str, str], dict[str, Any]] = {}
    for resource in mocks.resources:
        metadata = resource.inputs.get("metadata") or {}
        kind = resource.inputs.get("kind") or resource.typ.rsplit(":", 1)[-1]
        if metadata.get("name"):
            by_kind_and_name[(kind, metadata["name"])] = resource.inputs
    return by_kind_and_name


@pulumi.runtime.test
def test_cert_issuers_stack_enforces_namespace_scoped_pki_and_token_isolation() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    k8s_provider = k8s.Provider("k8s-test", kubeconfig="", context="test")
    stack = CertIssuersStack(
        "cert-issuers",
        CertIssuersStackArgs(),
        k8s_provider=k8s_provider,
    )

    def _assert_security_boundaries(_ids: list[str]) -> None:
        by_kind_and_name = _recorded_resources_by_kind_and_name(mocks)

        # No cluster-wide OpenBao PKI ClusterIssuers may exist; only ACME DNS-01 uses ClusterIssuer.
        for (kind, _name), doc in by_kind_and_name.items():
            if kind == "ClusterIssuer":
                assert "vault" not in doc["spec"]

        # Dedicated SAs never automount default tokens, and TokenRequest RBAC is restricted
        # to grafana's cert-manager-pg-client SA (never wildcard resourceNames).
        for sa_name in (CERT_MANAGER_DNS01_SA, GRAFANA_PKI_SERVICE_ACCOUNT):
            assert by_kind_and_name[("ServiceAccount", sa_name)]["automountServiceAccountToken"] is False

        token_role = by_kind_and_name[("Role", "cert-manager-pki-token-request")]
        assert token_role["metadata"]["namespace"] == GRAFANA_NAMESPACE
        assert token_role["rules"] == [
            {
                "apiGroups": [""],
                "resources": ["serviceaccounts/token"],
                "resourceNames": [GRAFANA_PKI_SERVICE_ACCOUNT],
                "verbs": ["create"],
            }
        ]
        token_role_binding = by_kind_and_name[("RoleBinding", "cert-manager-pki-token-request")]
        assert token_role_binding["subjects"] == [
            {
                "kind": "ServiceAccount",
                "name": CERT_MANAGER_CONTROLLER_SA,
                "namespace": CERT_MANAGER_NAMESPACE,
            }
        ]

        vss = by_kind_and_name[("VaultStaticSecret", CLOUDFLARE_DNS01_SECRET_NAME)]
        assert not vss["spec"]["path"].startswith("marin/")

        # Grafana's Issuer is namespace-scoped, uses TokenRequest auth (no secretRef),
        # and targets the independent Postgres client CA rather than the server CA.
        issuer = by_kind_and_name[("Issuer", OPENBAO_POSTGRES_CLIENT_ISSUER)]
        assert issuer["metadata"]["namespace"] == GRAFANA_NAMESPACE
        vault = issuer["spec"]["vault"]
        assert vault["path"] == "pki_pg_client/sign/grafana"
        k8s_auth = vault["auth"]["kubernetes"]
        assert "secretRef" not in k8s_auth
        assert k8s_auth["serviceAccountRef"]["name"] == GRAFANA_PKI_SERVICE_ACCOUNT

    return pulumi.Output.all(
        stack.cloudflare_dns01_secret.id,
        stack.letsencrypt_dns01_prod.id,
        stack.grafana_postgres_issuer.issuer.id,
    ).apply(_assert_security_boundaries)


@pulumi.runtime.test
def test_openbao_public_routes_issues_distinct_dns01_certificate() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)
    k8s_provider = k8s.Provider("k8s-test", kubeconfig="", context="test")
    routes = OpenBaoPublicRoutes(
        "openbao-public-routes",
        k8s_provider=k8s_provider,
        cluster_issuer=LETSENCRYPT_DNS01_PROD_ISSUER,
        ingress_class="traefik",
    )

    def _assert_cert(_ids: list[str]) -> None:
        by_kind_and_name = _recorded_resources_by_kind_and_name(mocks)
        cert = by_kind_and_name[("Certificate", OPENBAO_API_TLS_CERTIFICATE_NAME)]
        assert OPENBAO_API_TLS_CERTIFICATE_NAME != "openbao-tls"
        assert cert["spec"]["secretName"] == OPENBAO_API_TLS_SECRET_NAME
        assert cert["spec"]["dnsNames"] == ["openbao.oa.dev"]
        assert cert["spec"]["issuerRef"] == {
            "name": LETSENCRYPT_DNS01_PROD_ISSUER,
            "kind": "ClusterIssuer",
        }
        mw = by_kind_and_name[("Middleware", OPENBAO_CW_SPOKES_MIDDLEWARE_NAME)]
        assert mw["spec"]["ipAllowList"]["sourceRange"] == list(COREWEAVE_SPOKE_IP_RANGES)
        route = by_kind_and_name[("IngressRoute", "openbao-api")]
        assert route["spec"]["ingressClassName"] == "traefik"

    return pulumi.Output.all(
        routes.spokes_ipallowlist_middleware.id,
        routes.api_ingress_route.id,
    ).apply(_assert_cert)
