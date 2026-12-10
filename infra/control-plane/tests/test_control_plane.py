# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the CoreWeave control-plane, OpenBao, and Cloudflare Access stack."""

import json
from typing import Any

import pulumi
import pulumi_kubernetes as k8s
import pytest
from cert_issuers import (  # pyrefly: ignore[missing-import]
    CERT_MANAGER_CONTROLLER_SA,
    CERT_MANAGER_DNS01_SA,
    CLOUDFLARE_DNS01_SECRET_NAME,
    GRAFANA_PKI_SERVICE_ACCOUNT,
    GRAFANA_PKI_SIGN_PATH,
    GRAFANA_PKI_VAULT_ROLE,
    LOOM_PKI_SERVICE_ACCOUNT,
    LOOM_PKI_SIGN_PATH,
    LOOM_PKI_VAULT_ROLE,
    OPENBAO_POSTGRES_CLIENT_ISSUER,
    CertIssuersStack,
    CertIssuersStackArgs,
)
from cloudflare_access import (  # pyrefly: ignore[missing-import]
    GRAFANA_PUBLIC_HOST,
    IRIS_PUBLIC_HOST,
    IRIS_SERVICE_TOKENS,
    MARINA_AUTH_HOSTS,
    MARINA_PUBLIC_HOST,
    MARINA_PUBLIC_ONLY_HOSTS,
    MARINA_SERVICE_TOKENS,
    OPENBAO_OIDC_WELL_KNOWN_PATHS,
    OPENBAO_PUBLIC_HOST,
    CloudflareAccessArgs,
    CloudflareControlPlaneAccess,
)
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
    OPENBAO_ACTIVE_SERVICE_URL,
    OPENBAO_BACKUP_R2_SECRET_NAME,
    OPENBAO_BACKUP_SERVICE_ACCOUNT,
    build_default_vault_connection_manifest,
    build_openbao_helm_values,
    build_openbao_ingress_manifest,
    build_raft_backup_cronjob_manifest,
    build_vso_helm_values,
)
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks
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


def test_openbao_network_policy_blocks_iris_task_namespace() -> None:
    policies = build_control_plane_network_policies()[OPENBAO_NAMESPACE]
    by_port = _allowed_ingress_sources_by_port(policies)

    assert by_port[OPENBAO_API_PORT] == {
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
    assert "iris" not in by_port[OPENBAO_API_PORT]
    assert "iris" not in by_port[OPENBAO_RAFT_PORT]


def test_iris_hub_and_finelog_hub_network_policies_scope_ingress() -> None:
    policies = build_control_plane_network_policies()

    iris_hub_sources = _allowed_ingress_sources_by_port(policies[IRIS_HUB_NAMESPACE])
    assert iris_hub_sources == {
        IRIS_HUB_PORT: {"traefik", "loom", "iris-hub", "grafana", "marina"},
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

    grafana_egress = next(p for p in grafana_policies if p["metadata"]["name"] == "grafana-allow-egress")
    egress_rules = grafana_egress["spec"]["egress"]
    ns_egress_ports = _allowed_egress_ports_by_namespace(egress_rules)

    assert ns_egress_ports["kube-system"] == {("UDP", DNS_PORT), ("TCP", DNS_PORT)}
    assert ns_egress_ports[OPENBAO_NAMESPACE] == {("TCP", OPENBAO_API_PORT)}
    assert ns_egress_ports[IRIS_HUB_NAMESPACE] == {("TCP", IRIS_HUB_PORT)}
    assert ns_egress_ports[FINELOG_HUB_NAMESPACE] == {("TCP", FINELOG_HUB_PORT)}
    assert ns_egress_ports[POSTGRES_NAMESPACE] == {("TCP", POSTGRES_PORT)}
    assert "iris" not in ns_egress_ports
    _assert_public_https_egress_blocks_rfc1918(egress_rules)


def test_postgres_and_marina_network_policies_enforce_isolation() -> None:
    policies = build_control_plane_network_policies()

    pg_policies = policies[POSTGRES_NAMESPACE]
    pg_deny = next(p for p in pg_policies if p["metadata"]["name"] == "postgres-default-deny")
    assert set(pg_deny["spec"]["policyTypes"]) == {"Ingress", "Egress"}
    assert pg_deny["spec"]["egress"] == []
    assert not any(p["metadata"]["name"].endswith("-allow-acme-http01-solver") for p in pg_policies)

    pg_ingress = _allowed_ingress_sources_by_port(pg_policies)
    assert pg_ingress[POSTGRES_PORT] == {MARINA_NAMESPACE, GRAFANA_NAMESPACE, LOOM_NAMESPACE, POSTGRES_NAMESPACE}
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
    iris_marina_peers = [
        peer
        for policy in policies[IRIS_HUB_NAMESPACE]
        for rule in policy["spec"].get("ingress", [])
        for peer in rule.get("from", [])
        if peer.get("namespaceSelector", {}).get("matchLabels", {}).get(K8S_NAMESPACE_NAME_LABEL) == MARINA_NAMESPACE
    ]
    assert iris_marina_peers == [
        {
            "namespaceSelector": {"matchLabels": {K8S_NAMESPACE_NAME_LABEL: MARINA_NAMESPACE}},
            "podSelector": {"matchLabels": {"app": MARINA_WEB_APP}},
        }
    ]
    finelog_marina_peers = [
        peer
        for policy in policies[FINELOG_HUB_NAMESPACE]
        for rule in policy["spec"].get("ingress", [])
        for peer in rule.get("from", [])
        if peer.get("namespaceSelector", {}).get("matchLabels", {}).get(K8S_NAMESPACE_NAME_LABEL) == MARINA_NAMESPACE
    ]
    assert finelog_marina_peers == [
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
    assert ns_egress_ports[POSTGRES_NAMESPACE] == {("TCP", POSTGRES_PORT)}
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


def test_openbao_ingress_vso_and_backup_cronjob_contracts() -> None:
    ingress = build_openbao_ingress_manifest(
        host="openbao.oa.dev",
        ingress_class="traefik",
        cluster_issuer="letsencrypt-http01-prod",
    )
    assert ingress["metadata"]["annotations"]["cert-manager.io/cluster-issuer"] == "letsencrypt-http01-prod"
    assert ingress["spec"]["ingressClassName"] == "traefik"
    assert ingress["spec"]["tls"] == [{"hosts": ["openbao.oa.dev"], "secretName": "openbao-tls"}]
    backend = ingress["spec"]["rules"][0]["http"]["paths"][0]["backend"]["service"]
    assert backend == {"name": "openbao-active", "port": {"number": 8200}}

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
        r2_endpoint="https://example.r2.cloudflarestorage.com",
        snapshot_s3_uri="s3://marin-na/openbao-snapshots/",
    )
    assert cronjob["spec"]["schedule"] == "0 */6 * * *"
    pod_spec = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert pod_spec["serviceAccountName"] == OPENBAO_BACKUP_SERVICE_ACCOUNT
    assert pod_spec["nodeSelector"] == {CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE}

    # Init container captures Raft snapshot and never receives R2 upload secrets.
    init_env = {e["name"]: e for e in pod_spec["initContainers"][0]["env"]}
    assert "AWS_ACCESS_KEY_ID" not in init_env
    assert "AWS_SECRET_ACCESS_KEY" not in init_env
    assert "bao operator raft snapshot save" in pod_spec["initContainers"][0]["command"][2]

    # Upload container holds only R2 secret references and uploads to the R2 bucket path.
    upload_container = pod_spec["containers"][0]
    upload_env = {e["name"]: e for e in upload_container["env"]}
    assert upload_env["AWS_ACCESS_KEY_ID"]["valueFrom"]["secretKeyRef"]["name"] == OPENBAO_BACKUP_R2_SECRET_NAME
    assert upload_env["AWS_SECRET_ACCESS_KEY"]["valueFrom"]["secretKeyRef"]["name"] == OPENBAO_BACKUP_R2_SECRET_NAME
    assert "s3://marin-na/openbao-snapshots/" in upload_container["command"][2]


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
            iris_allowed_emails=("contractor@example.org",),
            openbao_operator_emails=("ops@openathena.ai",),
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
            expected_hosts.add(GRAFANA_PUBLIC_HOST)
        marina_all_hosts = set(MARINA_AUTH_HOSTS) | set(MARINA_PUBLIC_ONLY_HOSTS)
        if enable_marina_cutover:
            expected_hosts.update(marina_all_hosts)
        assert set(by_host.keys()) == expected_hosts
        for dns_res in dns_resources:
            assert protected_resources[dns_res.name] is True
            assert dns_res.inputs["type"] == "CNAME"
            assert dns_res.inputs["content"] == "control-plane.208261-marin-gpu.coreweave.app"
        if enable_dns_cutover:
            assert by_host["openbao.oa.dev"]["proxied"] is True
            assert by_host["iris.oa.dev"]["proxied"] is True
            assert by_host["finelog.oa.dev"]["proxied"] is False
            assert by_host["loom.oa.dev"]["proxied"] is False
        if enable_grafana_cutover:
            assert by_host[GRAFANA_PUBLIC_HOST]["proxied"] is True
        if enable_marina_cutover:
            assert marina_all_hosts == {
                "marina.oa.dev",
                "echo.oa.dev",
                "evaldash.oa.dev",
                "applets.marina.oa.dev",
                "filer.marina.oa.dev",
                "public.applets.marina.oa.dev",
                "atlas.oa.dev",
            }
            for host in marina_all_hosts:
                assert by_host[host]["proxied"] is True
                assert by_host[host]["ttl"] == 1

        token_resources = [
            r
            for r in mocks.resources
            if r.typ == "cloudflare:index/zeroTrustAccessServiceToken:ZeroTrustAccessServiceToken"
        ]
        assert {r.inputs["name"] for r in token_resources} == set(IRIS_SERVICE_TOKENS) | set(MARINA_SERVICE_TOKENS)
        assert "iris-marina" in IRIS_SERVICE_TOKENS
        assert set(MARINA_SERVICE_TOKENS) == {"marina-loom", "marina-ci"}

        apps = {
            r.inputs["domain"]: r.inputs
            for r in mocks.resources
            if r.typ == "cloudflare:index/zeroTrustAccessApplication:ZeroTrustAccessApplication"
        }
        expected_domains = {
            IRIS_PUBLIC_HOST,
            GRAFANA_PUBLIC_HOST,
            MARINA_PUBLIC_HOST,
            OPENBAO_PUBLIC_HOST,
            *(d for _, d in OPENBAO_OIDC_WELL_KNOWN_PATHS),
        }
        assert set(apps.keys()) == expected_domains
        for public_host in MARINA_PUBLIC_ONLY_HOSTS:
            assert public_host not in apps
        for _, oidc_domain in OPENBAO_OIDC_WELL_KNOWN_PATHS:
            oidc_policies = apps[oidc_domain]["policies"]
            assert len(oidc_policies) == 1
            assert oidc_policies[0]["decision"] == "bypass"

        # OpenBao must only permit explicit operator emails (never an email domain rule).
        openbao_policies = apps[OPENBAO_PUBLIC_HOST]["policies"]
        assert apps[OPENBAO_PUBLIC_HOST]["sessionDuration"] == "4h"
        assert len(openbao_policies) == 1
        for include in openbao_policies[0]["includes"]:
            assert "emailDomain" not in include
            assert "email_domain" not in include
            assert include["email"]["email"] == "ops@openathena.ai"

        # Iris permits openathena.ai + explicit email + only Iris service tokens (never Marina tokens).
        assert apps[IRIS_PUBLIC_HOST]["sessionDuration"] == "8h"
        iris_policies = {p["name"]: p for p in apps[IRIS_PUBLIC_HOST]["policies"]}
        assert iris_policies["Iris Service Tokens"]["decision"] == "non_identity"
        iris_token_ids = {
            inc.get("serviceToken", inc.get("service_token", {})).get("tokenId")
            or inc.get("serviceToken", inc.get("service_token", {})).get("token_id")
            for inc in iris_policies["Iris Service Tokens"]["includes"]
        }
        assert iris_token_ids == {f"service-token-{name}-id" for name in IRIS_SERVICE_TOKENS}

        # Marina covers all 5 authenticated hosts under one shared Access app (one `aud`),
        # excluding public unauthenticated applet hosts, and admits only Marina service tokens.
        marina_app = apps[MARINA_PUBLIC_HOST]
        assert marina_app["sessionDuration"] == "8h"
        assert marina_app["httpOnlyCookieAttribute"] is True
        assert marina_app["sameSiteCookieAttribute"] == "lax"
        assert marina_app["enableBindingCookie"] is True
        marina_destinations = marina_app["destinations"]
        assert [(d["type"], d["uri"]) for d in marina_destinations] == [("public", host) for host in MARINA_AUTH_HOSTS]
        marina_dest_uris = {d["uri"] for d in marina_destinations}
        for public_host in MARINA_PUBLIC_ONLY_HOSTS:
            assert public_host not in marina_dest_uris

        marina_policies = {p["name"]: p for p in marina_app["policies"]}
        assert marina_policies["Marina Human SSO"]["decision"] == "allow"
        marina_human_includes = marina_policies["Marina Human SSO"]["includes"]
        assert any(
            inc.get("emailDomain", inc.get("email_domain", {})).get("domain") == "openathena.ai"
            for inc in marina_human_includes
        )
        assert any(inc.get("email", {}).get("email") == "contractor@example.org" for inc in marina_human_includes)
        assert marina_policies["Marina Service Tokens"]["decision"] == "non_identity"
        marina_token_ids = {
            inc.get("serviceToken", inc.get("service_token", {})).get("tokenId")
            or inc.get("serviceToken", inc.get("service_token", {})).get("token_id")
            for inc in marina_policies["Marina Service Tokens"]["includes"]
        }
        assert marina_token_ids == {f"service-token-{name}-id" for name in MARINA_SERVICE_TOKENS}
        assert iris_token_ids.isdisjoint(marina_token_ids)

        # Grafana permits openathena.ai + explicit email with human SSO only.
        assert apps[GRAFANA_PUBLIC_HOST]["sessionDuration"] == "8h"
        grafana_policies = apps[GRAFANA_PUBLIC_HOST]["policies"]
        assert len(grafana_policies) == 1
        assert grafana_policies[0]["decision"] == "allow"
        grafana_includes = grafana_policies[0]["includes"]
        assert any(
            inc.get("emailDomain", inc.get("email_domain", {})).get("domain") == "openathena.ai"
            for inc in grafana_includes
        )
        assert any(inc.get("email", {}).get("email") == "contractor@example.org" for inc in grafana_includes)

    all_secrets_flagged = pulumi.Output.all(
        *[secret_out.is_secret() for secret_out in component.service_token_client_secrets.values()]
    )

    def _assert_secrets(flags: list[bool]) -> None:
        assert all(flags), "All Cloudflare service token client_secret outputs must be Pulumi secrets"

    return pulumi.Output.all(
        component.iris_aud,
        component.grafana_aud,
        component.marina_aud,
        component.openbao_aud,
        all_secrets_flagged.apply(_assert_secrets),
    ).apply(_assert_graph)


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


def test_cloudflare_access_rejects_empty_openbao_operators() -> None:
    with pytest.raises(ValueError, match="openbao_operator_emails"):
        CloudflareAccessArgs(
            zone_id="zone-123",
            account_id="acct-456",
            traefik_target="control-plane.208261-marin-gpu.coreweave.app",
            openbao_operator_emails=(),
        )


def _recorded_resources_by_kind_namespace_and_name(
    mocks: _RecordingMocks,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for resource in mocks.resources:
        metadata = resource.inputs.get("metadata") or {}
        kind = resource.inputs.get("kind") or resource.typ.rsplit(":", 1)[-1]
        if metadata.get("name"):
            by_key[(kind, metadata.get("namespace", ""), metadata["name"])] = resource.inputs
    return by_key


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
        by_key = _recorded_resources_by_kind_namespace_and_name(mocks)

        # No cluster-wide OpenBao PKI ClusterIssuers may exist; only ACME DNS-01 uses ClusterIssuer.
        for (kind, _namespace, _name), doc in by_key.items():
            if kind == "ClusterIssuer":
                assert "vault" not in doc["spec"]

        # DNS-01 SA never automounts default tokens and VSO never accesses secret/marin/*.
        assert (
            by_key[("ServiceAccount", CERT_MANAGER_NAMESPACE, CERT_MANAGER_DNS01_SA)]["automountServiceAccountToken"]
            is False
        )
        vss = by_key[("VaultStaticSecret", CERT_MANAGER_NAMESPACE, CLOUDFLARE_DNS01_SECRET_NAME)]
        assert not vss["spec"]["path"].startswith("marin/")

        # Grafana and Loom each get an isolated namespace-scoped Issuer, dedicated non-automounted
        # SA, and single-SA TokenRequest RBAC targeting only their own Postgres client PKI role.
        expected_issuers = (
            (GRAFANA_NAMESPACE, GRAFANA_PKI_SERVICE_ACCOUNT, GRAFANA_PKI_VAULT_ROLE, GRAFANA_PKI_SIGN_PATH),
            (LOOM_NAMESPACE, LOOM_PKI_SERVICE_ACCOUNT, LOOM_PKI_VAULT_ROLE, LOOM_PKI_SIGN_PATH),
        )
        for namespace, service_account, vault_role, pki_sign_path in expected_issuers:
            assert by_key[("ServiceAccount", namespace, service_account)]["automountServiceAccountToken"] is False

            token_role = by_key[("Role", namespace, "cert-manager-pki-token-request")]
            assert token_role["metadata"]["namespace"] == namespace
            assert token_role["rules"] == [
                {
                    "apiGroups": [""],
                    "resources": ["serviceaccounts/token"],
                    "resourceNames": [service_account],
                    "verbs": ["create"],
                }
            ]
            token_role_binding = by_key[("RoleBinding", namespace, "cert-manager-pki-token-request")]
            assert token_role_binding["metadata"]["namespace"] == namespace
            assert token_role_binding["subjects"] == [
                {
                    "kind": "ServiceAccount",
                    "name": CERT_MANAGER_CONTROLLER_SA,
                    "namespace": CERT_MANAGER_NAMESPACE,
                }
            ]

            issuer = by_key[("Issuer", namespace, OPENBAO_POSTGRES_CLIENT_ISSUER)]
            assert issuer["metadata"]["namespace"] == namespace
            vault = issuer["spec"]["vault"]
            assert vault["path"] == pki_sign_path
            k8s_auth = vault["auth"]["kubernetes"]
            assert "secretRef" not in k8s_auth
            assert k8s_auth["role"] == vault_role
            assert k8s_auth["serviceAccountRef"] == {"name": service_account, "audiences": ["vault"]}

        # Explicitly pin Loom's issuer to Codehealth only (never grafana/marina/postgres).
        loom_vault = by_key[("Issuer", LOOM_NAMESPACE, OPENBAO_POSTGRES_CLIENT_ISSUER)]["spec"]["vault"]
        assert loom_vault["path"] == "pki_pg_client/sign/codehealth"
        assert loom_vault["auth"]["kubernetes"]["role"] == "cert-manager-pg-loom"
        assert stack.namespaced_issuer_names == (
            f"{GRAFANA_NAMESPACE}/{OPENBAO_POSTGRES_CLIENT_ISSUER}",
            f"{LOOM_NAMESPACE}/{OPENBAO_POSTGRES_CLIENT_ISSUER}",
        )

    return pulumi.Output.all(
        stack.cloudflare_dns01_secret.id,
        stack.letsencrypt_dns01_prod.id,
        stack.grafana_postgres_issuer.issuer.id,
        stack.loom_postgres_issuer.issuer.id,
    ).apply(_assert_security_boundaries)
