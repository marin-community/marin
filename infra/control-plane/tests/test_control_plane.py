# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the CoreWeave control-plane, OpenBao, and Cloudflare Access stack."""

import re
from pathlib import Path
from typing import Any

import pulumi
import pytest
from cloudflare_access import (  # pyrefly: ignore[missing-import]
    IRIS_PUBLIC_HOST,
    IRIS_SERVICE_TOKENS,
    OPENBAO_OIDC_WELL_KNOWN_PATHS,
    OPENBAO_PUBLIC_HOST,
    CloudflareAccessArgs,
    CloudflareControlPlaneAccess,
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
    CONTROL_PLANE_LABEL_KEY,
    CONTROL_PLANE_LABEL_VALUE,
    CONTROL_PLANE_NAMESPACES,
    DNS_PORT,
    FINELOG_HUB_NAMESPACE,
    FINELOG_HUB_PORT,
    GRAFANA_NAMESPACE,
    GRAFANA_PORT,
    IRIS_HUB_NAMESPACE,
    IRIS_HUB_PORT,
    K8S_NAMESPACE_NAME_LABEL,
    KUEUE_NODE_LABEL_KEY,
    LOOM_NAMESPACE,
    LOOM_PORT,
    OPENBAO_API_PORT,
    OPENBAO_NAMESPACE,
    OPENBAO_RAFT_PORT,
    SYSTEM_CRITICAL_LABEL_KEY,
    ControlPlaneNodePoolSpec,
    build_control_plane_namespace_manifest,
    build_control_plane_network_policies,
    build_control_plane_nodepool_manifest,
)

CONTROL_PLANE_DIR = Path(__file__).resolve().parents[1]
POLICIES_DIR = CONTROL_PLANE_DIR / "openbao" / "policies"
BOOTSTRAP_SCRIPT = CONTROL_PLANE_DIR / "openbao" / "bootstrap.sh"

_HCL_PATH_BLOCK_RE = re.compile(
    r'path\s+"([^"]+)"\s*\{\s*capabilities\s*=\s*\[([^\]]*)\]\s*\}',
    re.MULTILINE,
)


def _parse_hcl_policy(path: Path) -> dict[str, set[str]]:
    text = path.read_text(encoding="utf-8")
    rules: dict[str, set[str]] = {}
    for match in _HCL_PATH_BLOCK_RE.finditer(text):
        secret_path = match.group(1)
        caps = {cap.strip().strip('"') for cap in match.group(2).split(",") if cap.strip()}
        rules[secret_path] = caps
    return rules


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

    assert by_port[OPENBAO_API_PORT] == {"iris-hub", "finelog-hub", "loom", "grafana", "traefik", "openbao"}
    assert by_port[OPENBAO_RAFT_PORT] == {"openbao"}
    assert by_port[ACME_HTTP01_SOLVER_PORT] == {"traefik"}
    assert "iris" not in by_port[OPENBAO_API_PORT]
    assert "iris" not in by_port[OPENBAO_RAFT_PORT]


def test_iris_hub_and_finelog_hub_network_policies_scope_ingress() -> None:
    policies = build_control_plane_network_policies()

    iris_hub_sources = _allowed_ingress_sources_by_port(policies[IRIS_HUB_NAMESPACE])
    assert iris_hub_sources == {
        IRIS_HUB_PORT: {"traefik", "loom", "iris-hub"},
        ACME_HTTP01_SOLVER_PORT: {"traefik"},
    }
    assert "iris" not in iris_hub_sources[IRIS_HUB_PORT]

    finelog_hub_sources = _allowed_ingress_sources_by_port(policies[FINELOG_HUB_NAMESPACE])
    assert finelog_hub_sources == {
        FINELOG_HUB_PORT: {"traefik", "iris-hub", "finelog-hub", "grafana"},
        ACME_HTTP01_SOLVER_PORT: {"traefik"},
    }
    assert "iris" not in finelog_hub_sources[FINELOG_HUB_PORT]

    grafana_sources = _allowed_ingress_sources_by_port(policies[GRAFANA_NAMESPACE])
    assert grafana_sources == {
        GRAFANA_PORT: {"traefik"},
        ACME_HTTP01_SOLVER_PORT: {"traefik"},
    }
    assert "iris" not in grafana_sources[GRAFANA_PORT]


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
        acme_policy = next(p for p in ns_policies if p["metadata"]["name"] == f"{ns}-allow-acme-http01-solver")
        assert acme_policy["spec"]["podSelector"] == {"matchLabels": {"acme.cert-manager.io/http01-solver": "true"}}

    allow_policy = next(p for p in loom_policies if p["metadata"]["name"] == "loom-allow-ingress-egress")
    egress_rules = allow_policy["spec"]["egress"]

    ip_blocks = [peer["ipBlock"] for rule in egress_rules for peer in rule.get("to", []) if "ipBlock" in peer]
    assert len(ip_blocks) == 1
    assert ip_blocks[0]["cidr"] == "0.0.0.0/0"
    for rfc1918 in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"):
        assert rfc1918 in ip_blocks[0]["except"]

    ns_egress_ports: dict[str, set[tuple[str, int]]] = {}
    for rule in egress_rules:
        for peer in rule.get("to", []):
            if "namespaceSelector" in peer:
                target_ns = peer["namespaceSelector"]["matchLabels"][K8S_NAMESPACE_NAME_LABEL]
                for port in rule.get("ports", []):
                    ns_egress_ports.setdefault(target_ns, set()).add((port["protocol"], port["port"]))

    assert ns_egress_ports["kube-system"] == {("UDP", DNS_PORT), ("TCP", DNS_PORT)}
    assert ns_egress_ports[OPENBAO_NAMESPACE] == {("TCP", OPENBAO_API_PORT)}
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


@pytest.mark.parametrize("enable_dns_cutover", [False, True])
@pulumi.runtime.test
def test_cloudflare_access_gating_and_policy_isolation(enable_dns_cutover: bool) -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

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
        ),
    )

    def _assert_graph(_: Any) -> None:
        dns_resources = [r for r in mocks.resources if r.typ == "cloudflare:index/dnsRecord:DnsRecord"]
        if not enable_dns_cutover:
            assert dns_resources == []
        else:
            by_host = {r.inputs["name"]: r.inputs for r in dns_resources}
            assert set(by_host.keys()) == {"openbao.oa.dev", "iris.oa.dev", "finelog.oa.dev", "loom.oa.dev"}
            assert by_host["openbao.oa.dev"]["proxied"] is True
            assert by_host["iris.oa.dev"]["proxied"] is True
            assert by_host["finelog.oa.dev"]["proxied"] is False
            assert by_host["loom.oa.dev"]["proxied"] is False

        token_resources = [
            r
            for r in mocks.resources
            if r.typ == "cloudflare:index/zeroTrustAccessServiceToken:ZeroTrustAccessServiceToken"
        ]
        assert {r.inputs["name"] for r in token_resources} == set(IRIS_SERVICE_TOKENS)

        apps = {
            r.inputs["domain"]: r.inputs
            for r in mocks.resources
            if r.typ == "cloudflare:index/zeroTrustAccessApplication:ZeroTrustAccessApplication"
        }
        expected_domains = {IRIS_PUBLIC_HOST, OPENBAO_PUBLIC_HOST, *(d for _, d in OPENBAO_OIDC_WELL_KNOWN_PATHS)}
        assert set(apps.keys()) == expected_domains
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

        # Iris permits openathena.ai + explicit email + 3 non-identity service tokens.
        assert apps[IRIS_PUBLIC_HOST]["sessionDuration"] == "8h"
        iris_policies = {p["name"]: p for p in apps[IRIS_PUBLIC_HOST]["policies"]}
        assert iris_policies["Iris Service Tokens"]["decision"] == "non_identity"
        assert len(iris_policies["Iris Service Tokens"]["includes"]) == len(IRIS_SERVICE_TOKENS)

    all_secrets_flagged = pulumi.Output.all(
        *[secret_out.is_secret() for secret_out in component.service_token_client_secrets.values()]
    )

    def _assert_secrets(flags: list[bool]) -> None:
        assert all(flags), "All Cloudflare service token client_secret outputs must be Pulumi secrets"

    return pulumi.Output.all(
        component.iris_aud,
        component.openbao_aud,
        all_secrets_flagged.apply(_assert_secrets),
    ).apply(_assert_graph)


def test_cloudflare_access_rejects_empty_openbao_operators() -> None:
    with pytest.raises(ValueError, match="openbao_operator_emails"):
        CloudflareAccessArgs(
            zone_id="zone-123",
            account_id="acct-456",
            traefik_target="control-plane.208261-marin-gpu.coreweave.app",
            openbao_operator_emails=(),
        )


def test_hcl_policies_enforce_least_privilege_path_isolation() -> None:
    expected_policies = {
        "operator-admin.hcl",
        "iris-hub.hcl",
        "iris-spoke.hcl",
        "finelog-hub.hcl",
        "finelog-spoke.hcl",
        "loom-control-plane.hcl",
        "loom-profile-claude.hcl",
        "loom-profile-belay.hcl",
        "loom-profile-pm.hcl",
        "loom-profile-ops-report.hcl",
        "grafana.hcl",
        "ci-main.hcl",
        "snapshot-backup.hcl",
        "cw-human-s3.hcl",
    }
    actual_policies = {p.name for p in POLICIES_DIR.glob("*.hcl")}
    assert actual_policies == expected_policies

    expected_workload_paths: dict[str, set[str]] = {
        "iris-hub.hcl": {
            "secret/data/iris/hub/*",
            "secret/data/shared/principal-directory",
            "identity/oidc/token/cw-iris-hub",
            "identity/oidc/token/cw-task-user",
            "identity/oidc/token/cw-task-belay",
        },
        "iris-spoke.hcl": {
            "secret/data/iris/spokes/{{cluster}}/*",
            "secret/data/shared/principal-directory",
            "identity/oidc/token/cw-iris-spoke",
            "identity/oidc/token/cw-task-user",
            "identity/oidc/token/cw-task-belay",
        },
        "finelog-hub.hcl": {
            "secret/data/finelog/hub/*",
            "identity/oidc/token/cw-finelog-hub",
        },
        "finelog-spoke.hcl": {
            "secret/data/finelog/spokes/{{cluster}}/*",
            "identity/oidc/token/cw-finelog-spoke",
        },
        "loom-control-plane.hcl": {"secret/data/loom/control-plane/*"},
        "loom-profile-claude.hcl": {"secret/data/loom/profiles/claude/*"},
        "loom-profile-belay.hcl": {"secret/data/loom/profiles/belay/*"},
        "loom-profile-pm.hcl": {"secret/data/loom/profiles/pm/*"},
        "loom-profile-ops-report.hcl": {"secret/data/loom/profiles/ops-report/*"},
        "grafana.hcl": {"secret/data/grafana/*"},
        "ci-main.hcl": {"secret/data/ci/main/*"},
        "snapshot-backup.hcl": {
            "sys/storage/raft/snapshot",
            "identity/oidc/token/cw-openbao-backup",
        },
        "cw-human-s3.hcl": {"identity/oidc/token/cw-human"},
    }

    for filename, expected_paths in expected_workload_paths.items():
        rules = _parse_hcl_policy(POLICIES_DIR / filename)
        assert set(rules.keys()) == expected_paths, f"{filename} path set mismatch: {rules}"
        for secret_path, caps in rules.items():
            assert caps == {"read"}, f"{filename} path {secret_path!r} must be read-only, got {caps}"

    operator_rules = _parse_hcl_policy(POLICIES_DIR / "operator-admin.hcl")
    assert operator_rules["sys/raw/*"] == {"deny"}
