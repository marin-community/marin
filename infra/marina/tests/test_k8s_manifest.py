# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Security and parity contract tests for the CoreWeave `cw-us-east-02a` Marina Kubernetes manifest."""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
import yaml
from marina.database_setup import DEFAULT_SERVICE_ROLE, PUBLIC_APPLET_READER_ROLE
from marina.host_bindings import AppletHostAccess, applet_domains_env, applet_host_access, normalize_hostname
from marina.runtime import load_runtime_config
from marina.server import MarinaConfig, MarinaSurface, reserved_applet_hosts

MARINA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MARINA_DIR.parents[1]
MANIFEST_PATH = MARINA_DIR / "k8s" / "cw-us-east-02a.yaml"
PULUMI_PROD_CONFIG_PATH = MARINA_DIR / "Pulumi.marin-marina.yaml"
IRIS_PROD_CONFIG_PATH = REPO_ROOT / "lib" / "iris" / "config" / "marin.yaml"

EXPECTED_UID = 10001
EXPECTED_SECRET_MODE = 0o440

MARINA_NAMESPACE = "marina"
CLOUDFLARE_MIDDLEWARE_NAME = "marina-cloudflare-only"
CLOUDFLARE_MIDDLEWARE_REF = f"{MARINA_NAMESPACE}-{CLOUDFLARE_MIDDLEWARE_NAME}@kubernetescrd"
CONTROL_PLANE_LABEL_KEY = "marin.oa.dev/control-plane"
FILE_ONLY_SECRETS = frozenset({"FINELOG_SIGNING_KEY", "IRIS_CF_ACCESS_CLIENT_SECRET", "MARINMIRROR_TOKEN"})


def _load_manifest_items() -> list[dict[str, Any]]:
    doc = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert doc["apiVersion"] == "v1"
    assert doc["kind"] == "List"
    items = list(doc["items"])
    assert items
    return items


def _pod_specs(items: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    specs: dict[tuple[str, str], dict[str, Any]] = {}
    for item in items:
        kind = item["kind"]
        name = item["metadata"]["name"]
        if kind == "Deployment":
            specs[(kind, name)] = item["spec"]["template"]["spec"]
        elif kind == "CronJob":
            specs[(kind, name)] = item["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    return specs


def _index_items(items: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for item in items:
        key = (item["kind"], item["metadata"]["name"])
        assert key not in indexed, f"duplicate manifest resource {key}"
        indexed[key] = item
    return indexed


def _pod_spec(workload: dict[str, Any]) -> dict[str, Any]:
    if workload["kind"] == "Deployment":
        return workload["spec"]["template"]["spec"]
    if workload["kind"] == "CronJob":
        return workload["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    raise AssertionError(f"unexpected workload kind {workload['kind']!r}")


def _container_by_name(pod_spec: dict[str, Any], name: str) -> dict[str, Any]:
    for container in pod_spec.get("containers", []):
        if container["name"] == name:
            return container
    raise AssertionError(f"container {name!r} not found")


def _env_map(container: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in container.get("env", [])}


def _env_literals(container: dict[str, Any], *, secret_placeholders: dict[str, str] | None = None) -> dict[str, str]:
    placeholders = secret_placeholders or {}
    values: dict[str, str] = {}
    for entry in container.get("env", []):
        name = entry["name"]
        if "value" in entry:
            values[name] = str(entry["value"])
        elif "valueFrom" in entry and name in placeholders:
            values[name] = placeholders[name]
    return values


def _projected_secret_items(pod_spec: dict[str, Any], volume_name: str) -> dict[str, tuple[str, str]]:
    """Map mounted filename -> (secret_name, secret_key) for a projected secret volume."""
    for volume in pod_spec.get("volumes", []):
        if volume["name"] != volume_name:
            continue
        projected = volume["projected"]
        assert projected.get("defaultMode") == EXPECTED_SECRET_MODE
        mapped: dict[str, tuple[str, str]] = {}
        for source in projected["sources"]:
            secret = source["secret"]
            for item in secret["items"]:
                mapped[item["path"]] = (secret["name"], item["key"])
        return mapped
    return {}


def test_cw_manifest_aligns_vso_paths_oidc_roles_and_blocks_job_spawn_rbac() -> None:
    items = _load_manifest_items()
    by_kind_name = {(item["kind"], item["metadata"]["name"]): item for item in items}

    # VSO path for marina-hourly-secrets matches marina-hourly.hcl.
    hourly_vss = by_kind_name[("VaultStaticSecret", "marina-hourly-secrets")]
    assert hourly_vss["spec"]["path"] == "marina/marinmirror"

    # Public applets authenticate with the dedicated read-only WIF role, never cw-marina.
    public_pod = _pod_specs(items)[("Deployment", "marina-public-applets")]
    cred_containers = [
        container
        for container in [*public_pod.get("initContainers", []), *public_pod["containers"]]
        if container["name"].startswith("cw-marina-creds-")
    ]
    assert len(cred_containers) == 2
    for container in cred_containers:
        assert "--role=cw-marina-public-ro" in container["command"]
        assert "--role=cw-marina" not in container["command"]

    # No Role in namespace marina grants batch/jobs creation (prevents SA/secret escalation).
    for item in items:
        if item["kind"] != "Role":
            continue
        for rule in item.get("rules", []):
            assert not ("batch" in rule.get("apiGroups", []) and "jobs" in rule.get("resources", []))

    marina_container = next(
        c for c in _pod_specs(items)[("Deployment", "marina")]["containers"] if c["name"] == "marina"
    )
    assert all(env["name"] != "EVALDASH_K8S_CRONJOB" for env in marina_container.get("env", []))


def test_cw_manifest_enforces_non_root_security_context_and_group_readable_secrets() -> None:
    items = _load_manifest_items()
    pod_specs = _pod_specs(items)
    assert set(pod_specs.keys()) == {
        ("Deployment", "marina"),
        ("Deployment", "marina-public-applets"),
        ("CronJob", "marina-hourly"),
        ("CronJob", "marina-evaldash"),
    }

    for (kind, name), pod_spec in pod_specs.items():
        assert pod_spec.get("automountServiceAccountToken") is False, f"{kind}/{name} must disable default SA token"
        assert pod_spec.get("securityContext") == {
            "runAsNonRoot": True,
            "runAsUser": EXPECTED_UID,
            "runAsGroup": EXPECTED_UID,
            "fsGroup": EXPECTED_UID,
            "seccompProfile": {"type": "RuntimeDefault"},
        }, f"{kind}/{name} has unexpected pod securityContext"

        for container in [*pod_spec.get("initContainers", []), *pod_spec["containers"]]:
            assert container.get("securityContext") == {
                "allowPrivilegeEscalation": False,
                "capabilities": {"drop": ["ALL"]},
            }, f"{kind}/{name} container {container['name']} missing hardened securityContext"

        for volume in pod_spec.get("volumes", []):
            if volume["name"] == "postgres-client":
                assert volume["secret"]["defaultMode"] == EXPECTED_SECRET_MODE
            elif volume["name"] == "rigging-secrets":
                assert volume["projected"]["defaultMode"] == EXPECTED_SECRET_MODE


def test_manifest_namespace_secret_references_and_no_inline_secrets() -> None:
    items = _load_manifest_items()
    by_key = _index_items(items)

    # Every resource lives in the marina namespace and never embeds inline Kubernetes Secrets.
    for item in items:
        assert item["metadata"]["namespace"] == MARINA_NAMESPACE
    assert not any(kind == "Secret" for kind, _ in by_key)
    assert not any(kind in {"ClusterIssuer", "ClusterRole", "ClusterRoleBinding"} for kind, _ in by_key)

    provisioned_secrets = {
        doc["spec"]["destination"]["name"] for (kind, _), doc in by_key.items() if kind == "VaultStaticSecret"
    } | {doc["spec"]["secretName"] for (kind, _), doc in by_key.items() if kind == "Certificate"}

    # Every secret referenced by any workload (env secretKeyRef or volume) must be provisioned.
    for (kind, name), doc in by_key.items():
        if kind not in {"Deployment", "CronJob"}:
            continue
        pod = _pod_spec(doc)
        for container in [*pod.get("initContainers", []), *pod.get("containers", [])]:
            for env in container.get("env", []):
                secret_ref = (env.get("valueFrom") or {}).get("secretKeyRef")
                if secret_ref is not None:
                    assert (
                        secret_ref["name"] in provisioned_secrets
                    ), f"{kind}/{name} env {env['name']} references unprovisioned secret {secret_ref['name']!r}"
        for volume in pod.get("volumes", []):
            if "secret" in volume:
                secret_name = volume["secret"]["secretName"]
                assert (
                    secret_name in provisioned_secrets
                ), f"{kind}/{name} volume {volume['name']} references unprovisioned secret {secret_name!r}"
            for source in (volume.get("projected") or {}).get("sources", []):
                if "secret" in source:
                    secret_name = source["secret"]["name"]
                    assert secret_name in provisioned_secrets, (
                        f"{kind}/{name} projected volume {volume['name']} references "
                        f"unprovisioned secret {secret_name!r}"
                    )


def test_mtls_pki_and_least_privilege_rbac() -> None:
    by_key = _index_items(_load_manifest_items())

    # Dedicated TokenRequest SA for namespace-scoped cert-manager Issuer is the only RBAC grant.
    assert {name for kind, name in by_key if kind == "Role"} == {"cert-manager-pki-token-request"}
    assert {name for kind, name in by_key if kind == "RoleBinding"} == {"cert-manager-pki-token-request"}

    pki_sa = by_key[("ServiceAccount", "cert-manager-pg-client")]
    assert pki_sa["automountServiceAccountToken"] is False

    token_role = by_key[("Role", "cert-manager-pki-token-request")]
    assert token_role["rules"] == [
        {
            "apiGroups": [""],
            "resources": ["serviceaccounts/token"],
            "resourceNames": ["cert-manager-pg-client"],
            "verbs": ["create"],
        }
    ]
    token_binding = by_key[("RoleBinding", "cert-manager-pki-token-request")]
    assert token_binding["subjects"] == [{"kind": "ServiceAccount", "name": "cert-manager", "namespace": "cert-manager"}]
    assert token_binding["roleRef"]["name"] == "cert-manager-pki-token-request"

    issuer = by_key[("Issuer", "openbao-postgres-client")]
    vault_spec = issuer["spec"]["vault"]
    assert vault_spec["path"] == "pki_pg_client/sign/marina"
    assert vault_spec["auth"]["kubernetes"]["role"] == "cert-manager-pg-marina"
    assert vault_spec["auth"]["kubernetes"]["serviceAccountRef"] == {
        "name": "cert-manager-pg-client",
        "audiences": ["vault"],
    }

    expected_certs = {
        "marina-postgres-client": DEFAULT_SERVICE_ROLE,
        "marina-public-ro-postgres-client": PUBLIC_APPLET_READER_ROLE,
    }
    for cert_name, expected_cn in expected_certs.items():
        cert = by_key[("Certificate", cert_name)]["spec"]
        assert cert["issuerRef"] == {"name": "openbao-postgres-client", "kind": "Issuer"}
        assert cert["commonName"] == expected_cn
        assert cert["secretName"] == cert_name
        assert cert["privateKey"] == {"algorithm": "ECDSA", "size": 256}
        assert cert["usages"] == ["client auth"]
        assert cert["duration"] == "72h"
        assert cert["renewBefore"] == "24h"


def test_passwordless_mtls_and_file_only_secrets_across_workloads() -> None:
    by_key = _index_items(_load_manifest_items())

    workloads = [
        ("Deployment", "marina", "marina", DEFAULT_SERVICE_ROLE, "marin-postgres-rw", "marina-postgres-client"),
        (
            "Deployment",
            "marina-public-applets",
            "marina-public-applets",
            PUBLIC_APPLET_READER_ROLE,
            "marin-postgres-ro",
            "marina-public-ro-postgres-client",
        ),
        (
            "CronJob",
            "marina-hourly",
            "marina-hourly",
            DEFAULT_SERVICE_ROLE,
            "marin-postgres-rw",
            "marina-postgres-client",
        ),
        (
            "CronJob",
            "marina-evaldash",
            "marina-evaldash",
            DEFAULT_SERVICE_ROLE,
            "marin-postgres-rw",
            "marina-postgres-client",
        ),
    ]
    for kind, name, container_name, expected_user, expected_host_prefix, expected_cert_secret in workloads:
        pod = _pod_spec(by_key[(kind, name)])
        assert pod["nodeSelector"] == {CONTROL_PLANE_LABEL_KEY: "true"}
        assert any(
            t["key"] == CONTROL_PLANE_LABEL_KEY and t["value"] == "true" and t["effect"] == "NoSchedule"
            for t in pod["tolerations"]
        )

        container = _container_by_name(pod, container_name)
        env = _env_map(container)
        # Sensitive keys must never be injected as container env vars.
        assert FILE_ONLY_SECRETS.isdisjoint(env.keys()), f"{kind}/{name} leaks file-only secret via env"

        parsed_db = urlparse(env["MARINA_DATABASE_URL"]["value"])
        assert parsed_db.scheme == "postgresql"
        assert parsed_db.username == expected_user
        assert parsed_db.password is None, f"{kind}/{name} embeds a static DB password"
        assert parsed_db.hostname == f"{expected_host_prefix}.postgres.svc.cluster.local"
        assert parsed_db.port == 5432
        assert parsed_db.path == "/marina"
        assert env["MARINA_DATABASE_SSLROOTCERT"]["value"] == "/etc/postgres-ca/ca.crt"
        assert env["MARINA_DATABASE_SSLCERT"]["value"] == "/etc/postgres-client/tls.crt"
        assert env["MARINA_DATABASE_SSLKEY"]["value"] == "/etc/postgres-client/tls.key"

        volumes = {vol["name"]: vol for vol in pod["volumes"]}
        assert volumes["postgres-ca"]["secret"]["secretName"] == "marin-internal-ca"
        assert volumes["postgres-client"]["secret"]["secretName"] == expected_cert_secret
        assert volumes["postgres-client"]["secret"]["defaultMode"] == EXPECTED_SECRET_MODE


def test_marina_public_applets_isolation() -> None:
    by_key = _index_items(_load_manifest_items())
    pod = _pod_spec(by_key[("Deployment", "marina-public-applets")])

    assert pod["serviceAccountName"] == "marina-public-applets"

    # OIDC sidecars must authenticate under the dedicated public-applets OpenBao K8s auth role.
    for creds_container in [*pod["initContainers"], _container_by_name(pod, "cw-marina-creds-refresher")]:
        assert "--k8s-role=marina-public-applets" in creds_container["command"]
        assert "--k8s-role=marina" not in creds_container["command"]

    app_container = _container_by_name(pod, "marina-public-applets")
    env = _env_map(app_container)
    assert env["MARINA_SURFACE"]["value"] == "public_applets"
    assert env["MARINA_REQUIRE_REGISTERED_APPS"]["value"] == "false"

    forbidden_env_prefixes = (
        "MARINA_CF_ACCESS_",
        "MARINA_APPLET_OPERATORS",
        "MARINA_FINELOG_",
        "FINELOG_",
        "MARINA_IRIS_",
        "IRIS_",
        "EVALDASH_",
        "MARINMIRROR_",
    )
    for key in env:
        assert not key.startswith(forbidden_env_prefixes), f"marina-public-applets exposes privileged env {key!r}"

    volume_names = {vol["name"] for vol in pod["volumes"]}
    assert "rigging-secrets" not in volume_names
    secret_names = {vol["secret"]["secretName"] for vol in pod["volumes"] if "secret" in vol}
    assert secret_names == {"marin-internal-ca", "marina-public-ro-postgres-client"}


def test_cronjobs_match_runtime_toml_and_least_privilege_secrets() -> None:
    by_key = _index_items(_load_manifest_items())
    runtime = load_runtime_config()

    hourly_vss = by_key[("VaultStaticSecret", "marina-hourly-secrets")]["spec"]
    assert hourly_vss["vaultAuthRef"] == "marina-hourly-auth"

    for runner_name, cronjob_name, expected_sa in (
        ("hourly", "marina-hourly", "marina-hourly"),
        ("evaldash", "marina-evaldash", "marina"),
    ):
        runner = runtime.runner(runner_name)
        cj = by_key[("CronJob", cronjob_name)]["spec"]
        assert cj["schedule"] == runner.schedule
        assert cj["concurrencyPolicy"] == "Forbid"
        job_spec = cj["jobTemplate"]["spec"]
        assert job_spec["backoffLimit"] == 0
        assert job_spec["activeDeadlineSeconds"] == runner.timeout
        pod = job_spec["template"]["spec"]
        assert pod["serviceAccountName"] == expected_sa
        assert pod["restartPolicy"] == "Never"
        container = _container_by_name(pod, cronjob_name)
        assert container["command"] == ["marina", "run", runner_name]

    # marina-hourly mounts only MARINMIRROR_TOKEN (no Finelog, CF Access, or Iris secrets).
    hourly_pod = _pod_spec(by_key[("CronJob", "marina-hourly")])
    hourly_container = _container_by_name(hourly_pod, "marina-hourly")
    hourly_env = _env_map(hourly_container)
    assert "MARINA_FINELOG_URL" not in hourly_env
    assert "FINELOG_SIGNING_ISSUER" not in hourly_env
    assert _projected_secret_items(hourly_pod, "rigging-secrets") == {
        "MARINMIRROR_TOKEN": ("marina-hourly-secrets", "MARINMIRROR_TOKEN"),
    }

    # marina-evaldash mounts no rigging-secrets (uses OIDC WIF for CoreWeave S3).
    evaldash_pod = _pod_spec(by_key[("CronJob", "marina-evaldash")])
    assert _projected_secret_items(evaldash_pod, "rigging-secrets") == {}

    # Authenticated marina Deployment mounts FINELOG_SIGNING_KEY and IRIS_CF_ACCESS_CLIENT_SECRET
    # as group-readable 0440 files (never MARINMIRROR_TOKEN).
    marina_pod = _pod_spec(by_key[("Deployment", "marina")])
    assert _projected_secret_items(marina_pod, "rigging-secrets") == {
        "FINELOG_SIGNING_KEY": ("marina-finelog", "FINELOG_SIGNING_KEY"),
        "IRIS_CF_ACCESS_CLIENT_SECRET": ("marina-iris-cf-access", "IRIS_CF_ACCESS_CLIENT_SECRET"),
    }


def test_deployments_parse_via_marina_config_and_match_prod_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    by_key = _index_items(_load_manifest_items())
    pulumi_prod = yaml.safe_load(PULUMI_PROD_CONFIG_PATH.read_text(encoding="utf-8"))["config"]
    prod_hosts = applet_host_access(
        [normalize_hostname(h) for h in pulumi_prod["marin-marina:applet_domains"]],
        [normalize_hostname(h) for h in pulumi_prod["marin-marina:public_applet_domains"]],
    )
    expected_domains = applet_domains_env(prod_hosts)
    expected_operators = frozenset(pulumi_prod["marin-marina:applet_operators"])

    iris_prod = yaml.safe_load(IRIS_PROD_CONFIG_PATH.read_text(encoding="utf-8"))
    expected_cf_team_domain = iris_prod["auth"]["cf_access"]["team_domain"]
    assert expected_cf_team_domain == "openathena-ai-pages.cloudflareaccess.com"

    # Authenticated deployment parses cleanly through MarinaConfig.from_env().
    marina_container = _container_by_name(_pod_spec(by_key[("Deployment", "marina")]), "marina")
    auth_env = _env_literals(
        marina_container,
        secret_placeholders={"MARINA_CF_ACCESS_AUDIENCE": "aud-test-marina"},
    )
    assert auth_env["MARINA_CF_ACCESS_TEAM_DOMAIN"] == "openathena-ai-pages.cloudflareaccess.com"
    monkeypatch.setattr("os.environ", dict(auth_env))
    auth_config = MarinaConfig.from_env()
    assert auth_config.surface is MarinaSurface.AUTHENTICATED
    assert auth_config.has_edge_auth is True
    assert auth_config.cf_access is not None
    assert auth_config.cf_access.team_domain == expected_cf_team_domain
    assert auth_config.require_registered_apps is True
    assert auth_config.applet_domains == frozenset(expected_domains[AppletHostAccess.AUTHENTICATED].split(","))
    assert auth_config.applet_operators == expected_operators
    assert reserved_applet_hosts(auth_config).isdisjoint(auth_config.applet_domains)

    # Public deployment parses cleanly through MarinaConfig.from_env().
    public_container = _container_by_name(
        _pod_spec(by_key[("Deployment", "marina-public-applets")]), "marina-public-applets"
    )
    public_env = _env_literals(public_container)
    monkeypatch.setattr("os.environ", dict(public_env))
    public_config = MarinaConfig.from_env()
    assert public_config.surface is MarinaSurface.PUBLIC_APPLETS
    assert public_config.has_edge_auth is False
    assert public_config.require_registered_apps is False
    assert public_config.applet_domains == frozenset(expected_domains[AppletHostAccess.PUBLIC].split(","))
    assert public_config.applet_operators == frozenset()
    assert reserved_applet_hosts(public_config).isdisjoint(public_config.applet_domains)

    # Both web deployments probe /healthz on port http.
    for container in (marina_container, public_container):
        for probe_name in ("readinessProbe", "livenessProbe"):
            http_get = container[probe_name]["httpGet"]
            assert http_get == {"path": "/healthz", "port": "http"}


def test_ingresses_cover_all_hosts_tls_sans_and_cloudflare_allowlist() -> None:
    by_key = _index_items(_load_manifest_items())
    pulumi_prod = yaml.safe_load(PULUMI_PROD_CONFIG_PATH.read_text(encoding="utf-8"))["config"]

    middleware = by_key[("Middleware", CLOUDFLARE_MIDDLEWARE_NAME)]
    cidrs = middleware["spec"]["ipAllowList"]["sourceRange"]
    networks = [ipaddress.ip_network(cidr, strict=True) for cidr in cidrs]
    assert any(net.version == 4 for net in networks)
    assert any(net.version == 6 for net in networks)

    auth_ingress = by_key[("Ingress", "marina-auth")]
    public_ingress = by_key[("Ingress", "marina-public")]

    expected_auth_hosts = {
        "marina.oa.dev",
        "applets.marina.oa.dev",
        "echo.oa.dev",
        "evaldash.oa.dev",
        *(normalize_hostname(h) for h in pulumi_prod["marin-marina:applet_domains"]),
    }
    expected_public_hosts = {
        "public.applets.marina.oa.dev",
        *(normalize_hostname(h) for h in pulumi_prod["marin-marina:public_applet_domains"]),
    }
    assert expected_auth_hosts.isdisjoint(expected_public_hosts)

    for ingress, expected_hosts, expected_service in (
        (auth_ingress, expected_auth_hosts, "marina"),
        (public_ingress, expected_public_hosts, "marina-public-applets"),
    ):
        annotations = ingress["metadata"]["annotations"]
        assert annotations["cert-manager.io/cluster-issuer"] == "letsencrypt-dns01-prod"
        assert annotations["traefik.ingress.kubernetes.io/router.middlewares"] == CLOUDFLARE_MIDDLEWARE_REF
        assert ingress["spec"]["ingressClassName"] == "traefik"

        tls_hosts = {host for entry in ingress["spec"]["tls"] for host in entry["hosts"]}
        rule_hosts = {rule["host"] for rule in ingress["spec"]["rules"]}
        assert tls_hosts == expected_hosts
        assert rule_hosts == expected_hosts

        for rule in ingress["spec"]["rules"]:
            paths = rule["http"]["paths"]
            assert len(paths) == 1
            assert paths[0]["path"] == "/"
            assert paths[0]["pathType"] == "Prefix"
            assert paths[0]["backend"]["service"] == {"name": expected_service, "port": {"number": 8080}}
