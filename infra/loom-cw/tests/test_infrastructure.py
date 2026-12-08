# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pulumi
import pytest
import yaml
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks

LOOM_CW_ROOT = Path(__file__).resolve().parents[1]
if str(LOOM_CW_ROOT) not in sys.path:
    sys.path.insert(0, str(LOOM_CW_ROOT))

from infrastructure import (  # noqa: E402  # pyrefly: ignore[missing-import]
    BLOCK_METRICS_MIDDLEWARE_NAME,
    CONTROL_PLANE_NODE_LABEL,
    CONTROL_PLANE_SECRET_NAME,
    CONTROL_PLANE_SECRETS_MOUNT_PATH,
    CONTROL_PLANE_TAINT_KEY,
    DIND_IMAGE,
    DIND_SOCKET_PATH,
    FORWARDED_HEADERS_MIDDLEWARE_NAME,
    LOOM_PORT,
    LOOM_STATE_MOUNT_PATH,
    LOOM_STATE_PVC_NAME,
    PRIVATE_EGRESS_EXCLUSIONS,
    PROFILE_SECRETS_ROOT,
    DeploymentConfig,
    Infrastructure,
    ProfileConfig,
    RemoteMcpConfig,
    create_infrastructure,
    deployment_manifest,
)

PINNED_TEST_IMAGE = "ghcr.io/marin-community/loom@sha256:" + "a" * 64


class RecordingMocks(Mocks):
    def __init__(self) -> None:
        self.resources: list[MockResourceArgs] = []

    def new_resource(self, args: MockResourceArgs):
        self.resources.append(args)
        outputs = dict(args.inputs)
        outputs.setdefault("name", args.name)
        if args.typ == "docker-build:index:Image":
            outputs["digest"] = "sha256:" + "b" * 64
            outputs["ref"] = f"{outputs['tags'][0]}@sha256:" + "b" * 64
        return f"{args.name}_id", outputs

    def call(self, args: MockCallArgs) -> tuple[dict[str, Any], list[tuple[str, str]] | None]:
        return dict(args.args), []


def load_cw_raw_config(*, manage_dns: bool = False) -> dict[str, Any]:
    raw_yaml = yaml.safe_load((LOOM_CW_ROOT / "Pulumi.cw-us-east-02a.yaml").read_text())
    prefix = "marin-loom-cw:"
    stripped = {key.removeprefix(prefix): value for key, value in raw_yaml["config"].items() if key.startswith(prefix)}
    stripped["image"] = PINNED_TEST_IMAGE
    stripped["manageDns"] = manage_dns
    return stripped


def load_cw_stack_config(*, manage_dns: bool = False) -> DeploymentConfig:
    return DeploymentConfig.from_mapping(load_cw_raw_config(manage_dns=manage_dns))


def run_stack(
    *, manage_dns: bool = False, config: DeploymentConfig | None = None
) -> tuple[Infrastructure, RecordingMocks]:
    mocks = RecordingMocks()
    pulumi.runtime.set_mocks(mocks, project="marin-loom-cw", stack="cw-us-east-02a", preview=False)
    infra = create_infrastructure(config or load_cw_stack_config(manage_dns=manage_dns))
    return infra, mocks


def all_settled(infra: Infrastructure) -> pulumi.Output[list[Any]]:
    outputs: list[pulumi.Input[Any]] = [
        infra.deployment.id,
        infra.service.id,
        infra.ingress.id,
        infra.metrics_ingress.id,
        infra.network_policy.id,
        *[auth.id for auth in infra.vault_auths],
        *[secret.id for secret in infra.vault_secrets],
    ]
    if infra.dns_record is not None:
        outputs.append(infra.dns_record.id)
    if infra.reconcile is not None:
        outputs.append(infra.reconcile.id)
    return pulumi.Output.all(*outputs)


def by_name(mocks: RecordingMocks, name: str) -> MockResourceArgs:
    return next(resource for resource in mocks.resources if resource.name == name)


def by_type(mocks: RecordingMocks, typ: str) -> list[MockResourceArgs]:
    return [resource for resource in mocks.resources if resource.typ == typ]


def _get(mapping: dict[str, Any], snake: str, camel: str) -> Any:
    return mapping.get(snake, mapping.get(camel))


def test_cw_stack_config_has_zero_gcp_secret_refs_and_preserves_safe_settings() -> None:
    stack_text = (LOOM_CW_ROOT / "Pulumi.cw-us-east-02a.yaml").read_text()
    assert "hai-gcp-models" not in stack_text
    assert "gcp-secret://" not in stack_text
    assert "projects/" not in stack_text

    config = load_cw_stack_config()
    manifest = json.loads(deployment_manifest(config))

    assert manifest["settings"]["auth.github_organizations"] == "Open-Athena:188075292"
    assert manifest["settings"]["connector.enabled"] == "true"
    assert manifest["settings"]["browser.allowed_origins"] == "https://marina.oa.dev,https://applets.marina.oa.dev"
    pr_rules = json.loads(manifest["settings"]["github.pull_request_rules"])
    assert {rule["name"] for rule in pr_rules} == {"pr-holistic-review", "agentic-lint"}

    oauth_ids = {client["client_id"] for client in manifest["oauth_clients"]}
    assert oauth_ids == {"claude-ai", "claude-code"}

    for entry in manifest["profiles"]:
        assert entry["profile"]["instructions"], f"profile {entry['profile']['name']} missing shared AGENTS.md"
        mcp_access = entry["profile"]["mcp_access"]
        assert mcp_access["mode"] != "all", f"profile {entry['profile']['name']} must enumerate explicit MCP groups"
        if entry["profile"]["name"] == "marina":
            assert mcp_access == {"mode": "groups", "groups": ["marina-read"]}
        else:
            assert "marina" not in mcp_access["groups"]
            assert "marina-read" not in mcp_access["groups"]
        for env_entry in entry["env"]:
            serialized = json.dumps(env_entry)
            assert "hai-gcp-models" not in serialized
            assert "gcp-secret://" not in serialized
            assert "projects/" not in serialized
            if "secret_ref" in env_entry:
                assert env_entry["secret_ref"].startswith(f"file:{PROFILE_SECRETS_ROOT}/")

    enabled_remote_groups = {
        remote["identity"].removeprefix("/").split("/", 1)[0] for remote in manifest["remote_mcps"] if remote["enabled"]
    }
    assert "marina-read" in enabled_remote_groups
    assert "marina" in enabled_remote_groups

    for watch in manifest["watches"]:
        assert watch["agent"]["prompt"], f"watch {watch['name']} missing shared prompt"


@pytest.mark.parametrize(
    "bad_ref",
    [
        "projects/hai-gcp-models/secrets/LOOM_CLAUDE_CODE_OAUTH_TOKEN/versions/latest",
        "gcp-secret://projects/hai-gcp-models/secrets/BELAY_CW_KEY_ID/versions/1",
        "file:/etc/passwd",
        "file:/run/rigging/secrets/../control-plane/LOOM_GITHUB_APP_PRIVATE_KEY",
    ],
)
def test_gcp_and_non_rigging_secret_refs_are_rejected(bad_ref: str) -> None:
    with pytest.raises(ValueError):
        ProfileConfig.parse(
            "belay",
            {
                "agent": "claude",
                "env": {"TOKEN": {"secretRef": bad_ref}},
            },
        )


def test_undeclared_profile_secret_bundle_and_path_traversal_are_rejected() -> None:
    base = load_cw_stack_config()
    bad_profile = ProfileConfig.parse(
        "rogue",
        {
            "agent": "claude",
            "env": {"TOKEN": {"secretRef": f"file:{PROFILE_SECRETS_ROOT}/undeclared/TOKEN"}},
        },
    )
    with pytest.raises(ValueError, match="undeclared secret bundle"):
        replace(base, profiles=(*base.profiles, bad_profile))

    with pytest.raises(ValueError, match="instruction file"):
        ProfileConfig.parse("bad", {"agent": "codex", "instructionsFile": "../../pyproject.toml"})


@pulumi.runtime.test
def test_rendered_deployment_pins_control_plane_nodepool_and_disables_k8s_sa_token():
    infra, mocks = run_stack()

    def check(_: object) -> None:
        deployment = by_name(mocks, "loom-deployment")
        spec = deployment.inputs["spec"]
        assert spec["replicas"] == 1
        assert spec["strategy"]["type"] == "Recreate"

        pod_spec = spec["template"]["spec"]
        node_selector = _get(pod_spec, "node_selector", "nodeSelector")
        assert node_selector[CONTROL_PLANE_NODE_LABEL] == "true"
        assert node_selector["kubernetes.io/arch"] == "amd64"

        tolerations = pod_spec["tolerations"]
        assert any(
            t["key"] == CONTROL_PLANE_TAINT_KEY
            and t["operator"] == "Equal"
            and t["value"] == "true"
            and t["effect"] == "NoSchedule"
            for t in tolerations
        )
        assert _get(pod_spec, "automount_service_account_token", "automountServiceAccountToken") is False
        assert _get(pod_spec, "enable_service_links", "enableServiceLinks") is False

        for sa in by_type(mocks, "kubernetes:core/v1:ServiceAccount"):
            assert _get(sa.inputs, "automount_service_account_token", "automountServiceAccountToken") is False

        loom_container = next(c for c in pod_spec["containers"] if c["name"] == "loom")
        env_map = {item["name"]: item["value"] for item in loom_container["env"] if "value" in item}
        assert env_map["LOOM_RUNNER"] == "docker"
        assert env_map["DOCKER_HOST"] == f"unix://{DIND_SOCKET_PATH}"
        assert env_map["LOOM_SESSION_ISOLATED_HOME"] == "true"
        assert "LOOM_SESSION_HOME_VOLUME" not in env_map
        assert env_map["LOOM_DATA_DIR"] == LOOM_STATE_MOUNT_PATH

        secret_ref_envs: dict[str, tuple[str, str]] = {}
        for item in loom_container["env"]:
            value_from = _get(item, "value_from", "valueFrom")
            if value_from:
                secret_ref = _get(value_from, "secret_key_ref", "secretKeyRef")
                assert "value" not in item
                secret_ref_envs[item["name"]] = (secret_ref["name"], secret_ref["key"])
        assert secret_ref_envs == {
            "MARINA_CF_ACCESS_CLIENT_ID": ("loom-marina-cf-access", "MARINA_CF_ACCESS_CLIENT_ID"),
            "MARINA_CF_ACCESS_CLIENT_SECRET": ("loom-marina-cf-access", "MARINA_CF_ACCESS_CLIENT_SECRET"),
        }

        pvc = by_name(mocks, "loom-state-pvc")
        assert pvc.inputs["metadata"]["name"] == LOOM_STATE_PVC_NAME
        assert pvc.inputs["spec"]["accessModes"] == ["ReadWriteOnce"]

        # Confirm zero GCP resources exist in the stack graph.
        assert not any(resource.typ.startswith("gcp:") for resource in mocks.resources)

    return all_settled(infra).apply(check)


@pulumi.runtime.test
def test_dind_sidecar_is_isolated_with_ephemeral_storage_and_zero_secrets():
    infra, mocks = run_stack()

    def check(_: object) -> None:
        pod_spec = by_name(mocks, "loom-deployment").inputs["spec"]["template"]["spec"]
        volumes = {vol["name"]: vol for vol in pod_spec["volumes"]}

        assert "emptyDir" in volumes["dind-storage"]
        assert "persistentVolumeClaim" not in volumes["dind-storage"]
        assert "emptyDir" in volumes["dind-socket"]

        dind = next(c for c in pod_spec["containers"] if c["name"] == "dind")
        assert dind["image"] == DIND_IMAGE
        assert f"--host=unix://{DIND_SOCKET_PATH}" in dind["args"]
        dind_env = {item["name"]: item["value"] for item in dind["env"]}
        assert dind_env == {"DOCKER_TLS_CERTDIR": ""}
        assert not _get(dind, "env_from", "envFrom")
        assert not any(_get(item, "value_from", "valueFrom") for item in dind["env"])

        init_containers = _get(pod_spec, "init_containers", "initContainers")
        for init in init_containers:
            assert not _get(init, "env_from", "envFrom")
            assert not any(_get(item, "value_from", "valueFrom") for item in init["env"])
            init_mounts = {m["name"] for m in _get(init, "volume_mounts", "volumeMounts")}
            assert "control-plane-secrets" not in init_mounts
            assert not any(name.startswith("profile-secret-") for name in init_mounts)

        dind_mounts = {m["name"]: m for m in _get(dind, "volume_mounts", "volumeMounts")}
        assert set(dind_mounts) == {"dind-socket", "dind-storage", "dind-daemon-config"}
        assert dind_mounts["dind-storage"]["mountPath"] == "/var/lib/docker"
        assert "control-plane-secrets" not in dind_mounts
        assert not any(name.startswith("profile-secret-") for name in dind_mounts)

        assert dind["resources"]["limits"]["ephemeral-storage"] == "200Gi"
        assert dind["resources"]["limits"]["cpu"]
        assert dind["resources"]["limits"]["memory"]

        daemon_cfg = json.loads(by_name(mocks, "loom-dind-config").inputs["data"]["daemon.json"])
        assert daemon_cfg["icc"] is False
        assert daemon_cfg["no-new-privileges"] is True
        assert daemon_cfg["userland-proxy"] is False
        assert daemon_cfg["default-ulimits"]["core"]["Hard"] == 0

        loom = next(c for c in pod_spec["containers"] if c["name"] == "loom")
        loom_sec = _get(loom, "security_context", "securityContext")
        assert _get(loom_sec, "allow_privilege_escalation", "allowPrivilegeEscalation") is False
        assert loom_sec["capabilities"]["drop"] == ["ALL"]

    return all_settled(infra).apply(check)


@pulumi.runtime.test
def test_vso_vault_auth_and_scoped_static_secrets():
    infra, mocks = run_stack()

    def check(_: object) -> None:
        vault_auths = by_type(mocks, "kubernetes:secrets.hashicorp.com/v1beta1:VaultAuth")
        auth_by_name = {
            r.inputs["metadata"]["name"]: (
                r.inputs["metadata"]["namespace"],
                r.inputs["spec"]["method"],
                r.inputs["spec"]["vaultConnectionRef"],
                r.inputs["spec"]["kubernetes"]["role"],
                r.inputs["spec"]["kubernetes"]["serviceAccount"],
            )
            for r in vault_auths
        }
        assert auth_by_name == {
            "loom-control-plane-auth": (
                "loom",
                "kubernetes",
                "openbao/default",
                "loom-control-plane",
                "loom-control-plane",
            ),
            "loom-profile-claude-auth": (
                "loom",
                "kubernetes",
                "openbao/default",
                "loom-profile-claude",
                "loom-profile-claude",
            ),
            "loom-profile-belay-auth": (
                "loom",
                "kubernetes",
                "openbao/default",
                "loom-profile-belay",
                "loom-profile-belay",
            ),
            "loom-profile-pm-auth": ("loom", "kubernetes", "openbao/default", "loom-profile-pm", "loom-profile-pm"),
            "loom-profile-ops-report-auth": (
                "loom",
                "kubernetes",
                "openbao/default",
                "loom-profile-ops-report",
                "loom-profile-ops-report",
            ),
        }

        vso_secrets = by_type(mocks, "kubernetes:secrets.hashicorp.com/v1beta1:VaultStaticSecret")
        api_paths_by_dest = {
            r.inputs["spec"]["destination"]["name"]: (
                r.inputs["spec"]["vaultAuthRef"],
                r.inputs["spec"]["mount"],
                r.inputs["spec"]["type"],
                r.inputs["spec"]["path"],
                r.inputs["metadata"]["annotations"]["marin.oa.dev/openbao-api-path"],
            )
            for r in vso_secrets
        }
        assert api_paths_by_dest == {
            CONTROL_PLANE_SECRET_NAME: (
                "loom-control-plane-auth",
                "secret",
                "kv-v2",
                "loom/control-plane/env",
                "secret/data/loom/control-plane/env",
            ),
            "loom-marina-cf-access": (
                "loom-control-plane-auth",
                "secret",
                "kv-v2",
                "loom/control-plane/marina-cf-access",
                "secret/data/loom/control-plane/marina-cf-access",
            ),
            "loom-profile-claude-secrets": (
                "loom-profile-claude-auth",
                "secret",
                "kv-v2",
                "loom/profiles/claude/env",
                "secret/data/loom/profiles/claude/env",
            ),
            "loom-profile-belay-secrets": (
                "loom-profile-belay-auth",
                "secret",
                "kv-v2",
                "loom/profiles/belay/env",
                "secret/data/loom/profiles/belay/env",
            ),
            "loom-profile-pm-secrets": (
                "loom-profile-pm-auth",
                "secret",
                "kv-v2",
                "loom/profiles/pm/env",
                "secret/data/loom/profiles/pm/env",
            ),
            "loom-profile-ops-report-secrets": (
                "loom-profile-ops-report-auth",
                "secret",
                "kv-v2",
                "loom/profiles/ops-report/env",
                "secret/data/loom/profiles/ops-report/env",
            ),
        }

        pod_spec = by_name(mocks, "loom-deployment").inputs["spec"]["template"]["spec"]
        loom = next(c for c in pod_spec["containers"] if c["name"] == "loom")
        loom_mounts = {m["name"]: m for m in _get(loom, "volume_mounts", "volumeMounts")}
        assert loom_mounts["control-plane-secrets"]["mountPath"] == CONTROL_PLANE_SECRETS_MOUNT_PATH
        assert loom_mounts["control-plane-secrets"]["readOnly"] is True
        for bundle in ("claude", "belay", "pm", "ops-report"):
            mount = loom_mounts[f"profile-secret-{bundle}"]
            assert mount["mountPath"] == f"{PROFILE_SECRETS_ROOT}/{bundle}"
            assert mount["readOnly"] is True

    return all_settled(infra).apply(check)


@pulumi.runtime.test
def test_ingress_keeps_connector_public_and_blocks_metrics():
    infra, mocks = run_stack()

    def check(_: object) -> None:
        main_ingress = by_name(mocks, "loom-ingress")
        annotations = main_ingress.inputs["metadata"]["annotations"]
        assert annotations["cert-manager.io/cluster-issuer"] == "letsencrypt-http01-prod"
        assert (
            annotations["traefik.ingress.kubernetes.io/router.middlewares"]
            == f"loom-{FORWARDED_HEADERS_MIDDLEWARE_NAME}@kubernetescrd"
        )
        assert main_ingress.inputs["spec"]["ingressClassName"] == "traefik"
        assert main_ingress.inputs["spec"]["rules"][0]["host"] == "loom.oa.dev"
        assert main_ingress.inputs["spec"]["rules"][0]["http"]["paths"][0]["path"] == "/"

        forwarded_mw = by_name(mocks, "loom-forwarded-headers-middleware")
        assert forwarded_mw.inputs["spec"]["headers"]["customRequestHeaders"] == {"X-Loom-Forwarded": "1"}

        metrics_ingress = by_name(mocks, "loom-block-metrics-ingress")
        assert (
            metrics_ingress.inputs["metadata"]["annotations"]["traefik.ingress.kubernetes.io/router.middlewares"]
            == f"loom-{BLOCK_METRICS_MIDDLEWARE_NAME}@kubernetescrd"
        )
        assert metrics_ingress.inputs["spec"]["rules"][0]["http"]["paths"][0]["path"] == "/metrics"

        block_mw = by_name(mocks, "loom-block-metrics-middleware")
        assert block_mw.inputs["spec"]["ipAllowList"]["sourceRange"] == ["127.0.0.1/32"]

    return all_settled(infra).apply(check)


@pulumi.runtime.test
def test_network_policy_blocks_k8s_api_and_iris_namespace():
    infra, mocks = run_stack()

    def check(_: object) -> None:
        netpol = by_name(mocks, "loom-isolation-network-policy")
        spec = netpol.inputs["spec"]
        assert spec["policyTypes"] == ["Ingress", "Egress"]

        ingress_from = spec["ingress"][0]["from"][0]["namespaceSelector"]["matchLabels"]
        assert ingress_from == {"kubernetes.io/metadata.name": "traefik"}
        assert spec["ingress"][0]["ports"] == [{"protocol": "TCP", "port": LOOM_PORT}]

        egress_rules = spec["egress"]
        assert len(egress_rules) == 3

        openbao_rule = next(r for r in egress_rules if any(p["port"] == 8200 for p in r["ports"]))
        assert openbao_rule["to"][0]["namespaceSelector"]["matchLabels"] == {"kubernetes.io/metadata.name": "openbao"}

        public_rule = next(r for r in egress_rules if any(p["port"] == 443 for p in r["ports"]))
        ip_block = public_rule["to"][0]["ipBlock"]
        assert ip_block["cidr"] == "0.0.0.0/0"
        assert set(ip_block["except"]) == set(PRIVATE_EGRESS_EXCLUSIONS)

        for rule in egress_rules:
            for peer in rule["to"]:
                ns_labels = peer.get("namespaceSelector", {}).get("matchLabels", {})
                assert ns_labels.get("kubernetes.io/metadata.name") != "iris"

    return all_settled(infra).apply(check)


@pulumi.runtime.test
def test_bringup_omits_dns_record_and_wires_reconcile_configmap():
    infra, mocks = run_stack(manage_dns=False)

    def check(_: object) -> None:
        assert not by_type(mocks, "cloudflare:index/dnsRecord:DnsRecord")

        cm = by_name(mocks, "loom-deployment-manifest")
        assert "deployment.json" in cm.inputs["data"]
        assert "/api/deployment/reconcile" in cm.inputs["data"]["reconcile.sh"]

        reconcile = by_name(mocks, "loom-reconcile")
        assert reconcile.inputs["environment"]["LOOM_KUBE_CONTEXT"] == "marin-gpu_US-EAST-02A"
        assert reconcile.inputs["environment"]["LOOM_NAMESPACE"] == "loom"

    return all_settled(infra).apply(check)


@pulumi.runtime.test
def test_dns_cutover_creates_unproxied_cloudflare_cname():
    infra, mocks = run_stack(manage_dns=True)

    def check(_: object) -> None:
        dns = by_name(mocks, "loom-dns-cname")
        assert dns.inputs["name"] == "loom.oa.dev"
        assert dns.inputs["type"] == "CNAME"
        assert dns.inputs["content"] == "control-plane.208261-marin-gpu.coreweave.app"
        assert dns.inputs["proxied"] is False

    return all_settled(infra).apply(check)


def test_cw_stack_wires_marina_remote_mcps_with_cf_access_service_token_auth() -> None:
    config = load_cw_stack_config()
    manifest_text = deployment_manifest(config)
    manifest = json.loads(manifest_text)

    assert manifest["remote_mcps"] == [
        {
            "identity": "/marina-read/api",
            "label": "Marina read-only API",
            "description": "Search and call read-only checked-in Marina application APIs",
            "url": "https://marina.oa.dev/api/marina/mcp/read/",
            "auth": {
                "type": "cf_access_service_token",
                "client_id_env": "MARINA_CF_ACCESS_CLIENT_ID",
                "client_secret_env": "MARINA_CF_ACCESS_CLIENT_SECRET",
            },
            "enabled": True,
        },
        {
            "identity": "/marina/api",
            "label": "Marina API",
            "description": "Search and call checked-in Marina application APIs",
            "url": "https://marina.oa.dev/api/marina/mcp/",
            "auth": {
                "type": "cf_access_service_token",
                "client_id_env": "MARINA_CF_ACCESS_CLIENT_ID",
                "client_secret_env": "MARINA_CF_ACCESS_CLIENT_SECRET",
            },
            "enabled": True,
        },
    ]
    assert "vaultPath" not in manifest_text
    assert "vault_path" not in manifest_text
    assert "loom/control-plane/marina-cf-access" not in manifest_text


def test_remote_mcps_manifest_order_is_deterministic_and_supports_all_auth_modes() -> None:
    raw = load_cw_raw_config()
    raw["settings"] = {}
    raw["profiles"] = {}
    raw["githubFederations"] = []
    raw["githubPullRequestRules"] = None
    raw["watches"] = {}
    raw["oauthClients"] = {}
    raw["pruneDeployment"] = True
    raw["remoteMcps"] = [
        {
            "identity": "/zeta/api",
            "label": "Zeta",
            "url": "https://zeta.oa.dev/mcp/",
            "auth": {
                "type": "environment",
                "header": "Authorization",
                "environment": "ZETA_API_TOKEN",
                "prefix": "Bearer ",
            },
        },
        {
            "identity": "/alpha/api",
            "label": "Alpha",
            "url": "https://alpha.oa.dev/mcp/",
            "auth": {"type": "none"},
            "enabled": False,
        },
        {
            "identity": "/mid/api",
            "label": "Mid",
            "url": "https://mid.oa.dev/mcp/",
            "auth": {
                "type": "cf_access_service_token",
                "client_id_env": "MID_CF_ACCESS_CLIENT_ID",
                "client_secret_env": "MID_CF_ACCESS_CLIENT_SECRET",
            },
        },
    ]

    config = DeploymentConfig.from_mapping(raw)
    manifest = json.loads(deployment_manifest(config))
    assert [entry["identity"] for entry in manifest["remote_mcps"]] == ["/alpha/api", "/mid/api", "/zeta/api"]
    assert manifest["remote_mcps"][0]["auth"] == {"type": "none"}
    assert manifest["remote_mcps"][0]["enabled"] is False
    assert manifest["remote_mcps"][1]["auth"] == {
        "type": "cf_access_service_token",
        "client_id_env": "MID_CF_ACCESS_CLIENT_ID",
        "client_secret_env": "MID_CF_ACCESS_CLIENT_SECRET",
    }
    assert manifest["remote_mcps"][2]["auth"] == {
        "type": "environment",
        "header": "Authorization",
        "environment": "ZETA_API_TOKEN",
        "prefix": "Bearer ",
    }


@pulumi.runtime.test
def test_remote_mcp_without_dedicated_vault_path_reuses_control_plane_env_secret():
    raw = load_cw_raw_config()
    raw["remoteMcps"] = [
        {
            "identity": "/marina-read/api",
            "label": "Marina read-only API",
            "url": "https://marina.oa.dev/api/marina/mcp/read/",
            "auth": {
                "type": "cf_access_service_token",
                "clientIdEnv": "MARINA_CF_ACCESS_CLIENT_ID",
                "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
            },
        }
    ]
    infra, mocks = run_stack(config=DeploymentConfig.from_mapping(raw))

    def check(_: object) -> None:
        vso_destinations = {
            r.inputs["spec"]["destination"]["name"]
            for r in by_type(mocks, "kubernetes:secrets.hashicorp.com/v1beta1:VaultStaticSecret")
        }
        assert "loom-marina-cf-access" not in vso_destinations
        assert CONTROL_PLANE_SECRET_NAME in vso_destinations

        pod_spec = by_name(mocks, "loom-deployment").inputs["spec"]["template"]["spec"]
        loom = next(c for c in pod_spec["containers"] if c["name"] == "loom")
        assert not any(_get(item, "value_from", "valueFrom") for item in loom["env"])

    return all_settled(infra).apply(check)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"identity": "/marina/.."}, "segments"),
        ({"identity": "/github/api"}, "reserved"),
        ({"url": "http://marina.oa.dev/api/marina/mcp/"}, "HTTPS"),
        ({"url": "https://user:pass@marina.oa.dev/api/marina/mcp/"}, "HTTPS"),
        ({"auth": {"type": "iap", "audience": "client-id"}}, "not supported on CoreWeave"),
        (
            {"auth": {"type": "environment", "header": "Bad Header", "environment": "TOKEN"}},
            "header",
        ),
        (
            {"auth": {"type": "environment", "header": "Authorization", "environment": "LOOM_TOKEN"}},
            "non-reserved environment",
        ),
        (
            {
                "auth": {
                    "type": "environment",
                    "header": "Authorization",
                    "environment": "API_TOKEN",
                    "prefix": "Bearer\nInjected",
                }
            },
            "single line",
        ),
        (
            {
                "auth": {
                    "type": "cf_access_service_token",
                    "clientIdEnv": "123456.access",
                    "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
                }
            },
            "non-reserved environment",
        ),
        (
            {
                "auth": {
                    "type": "cf_access_service_token",
                    "clientIdEnv": "LOOM_GITHUB_CLIENT_ID",
                    "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
                }
            },
            "non-reserved environment",
        ),
        (
            {
                "auth": {
                    "type": "cf_access_service_token",
                    "clientIdEnv": "DOCKER_HOST",
                    "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
                }
            },
            "non-reserved environment",
        ),
        (
            {
                "auth": {
                    "type": "cf_access_service_token",
                    "clientId": "plaintext-id.access",
                    "clientSecret": "plaintext-secret",
                }
            },
            "unsupported fields",
        ),
        (
            {
                "auth": {
                    "type": "cf_access_service_token",
                    "clientIdEnv": "MARINA_CF_ACCESS_CLIENT_ID",
                    "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
                    "vaultPath": "marina/cf-access",
                }
            },
            "loom/control-plane/",
        ),
        (
            {
                "auth": {
                    "type": "cf_access_service_token",
                    "clientIdEnv": "MARINA_CF_ACCESS_CLIENT_ID",
                    "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
                    "vaultPath": "loom/control-plane/../marina/cf-access",
                }
            },
            "leaf",
        ),
        (
            {
                "auth": {
                    "type": "cf_access_service_token",
                    "clientIdEnv": "MARINA_CF_ACCESS_CLIENT_ID",
                    "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
                    "vaultPath": "projects/hai-gcp-models/secrets/marina/versions/latest",
                }
            },
            "GCP Secret Manager",
        ),
    ],
)
def test_remote_mcp_rejects_unsafe_configurations(override: dict[str, object], match: str) -> None:
    value: dict[str, object] = {
        "identity": "/marina-read/api",
        "label": "Marina read-only API",
        "url": "https://marina.oa.dev/api/marina/mcp/read/",
        "auth": {"type": "none"},
    }
    value.update(override)
    with pytest.raises(ValueError, match=match):
        RemoteMcpConfig.parse(value)


def test_deployment_config_rejects_duplicate_conflicting_and_colliding_remote_mcps() -> None:
    base_entry = {
        "identity": "/marina-read/api",
        "label": "Marina read-only API",
        "url": "https://marina.oa.dev/api/marina/mcp/read/",
        "auth": {
            "type": "cf_access_service_token",
            "vaultPath": "loom/control-plane/marina-cf-access",
            "clientIdEnv": "MARINA_CF_ACCESS_CLIENT_ID",
            "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
        },
    }

    raw_dup = load_cw_raw_config()
    raw_dup["remoteMcps"] = [base_entry, dict(base_entry)]
    with pytest.raises(ValueError, match="duplicate remote MCP identity"):
        DeploymentConfig.from_mapping(raw_dup)

    raw_conflict = load_cw_raw_config()
    raw_conflict["remoteMcps"] = [
        base_entry,
        {
            **base_entry,
            "identity": "/marina/api",
            "auth": {
                "type": "cf_access_service_token",
                "vaultPath": "loom/control-plane/other-cf-access",
                "clientIdEnv": "MARINA_CF_ACCESS_CLIENT_ID",
                "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
            },
        },
    ]
    with pytest.raises(ValueError, match="conflicting OpenBao paths"):
        DeploymentConfig.from_mapping(raw_conflict)

    for colliding_leaf in ("control-plane-secrets", "tls", "profile-claude-secrets"):
        raw_collide = load_cw_raw_config()
        raw_collide["remoteMcps"] = [
            {
                **base_entry,
                "auth": {
                    "type": "cf_access_service_token",
                    "vaultPath": f"loom/control-plane/{colliding_leaf}",
                    "clientIdEnv": "MARINA_CF_ACCESS_CLIENT_ID",
                    "clientSecretEnv": "MARINA_CF_ACCESS_CLIENT_SECRET",
                },
            }
        ]
        with pytest.raises(ValueError, match="collides with reserved Kubernetes Secret"):
            DeploymentConfig.from_mapping(raw_collide)
