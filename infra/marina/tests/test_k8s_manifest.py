# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Security and internal-consistency tests for the CoreWeave `cw-us-east-02a` Marina manifest."""

from __future__ import annotations

import ipaddress
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
import yaml
from marina.database_setup import DEFAULT_SERVICE_ROLE
from marina.runtime import load_runtime_config
from marina.server import MarinaConfig, MarinaSurface, reserved_applet_hosts

MARINA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MARINA_DIR.parents[1]
MANIFEST_PATH = MARINA_DIR / "k8s" / "cw-us-east-02a.yaml"
IRIS_PROD_CONFIG_PATH = REPO_ROOT / "lib" / "iris" / "config" / "marin.yaml"

EXPECTED_SECRET_MODE = 0o440
MARINA_NAMESPACE = "marina"
FILE_ONLY_SECRETS = frozenset({"FINELOG_SIGNING_KEY", "IRIS_CF_ACCESS_CLIENT_SECRET", "MARINMIRROR_TOKEN"})
DURATION_RE = re.compile(r"^(\d+)(s|m|h)$")


@dataclass(frozen=True)
class ResolvedFile:
    kind: str
    source: str
    key: str
    volume_name: str
    read_only: bool
    default_mode: int | None


def _load_manifest_items() -> list[dict[str, Any]]:
    doc = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert doc["apiVersion"] == "v1"
    assert doc["kind"] == "List"
    items = list(doc["items"])
    assert items
    return items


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


def _pod_specs(items: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (item["kind"], item["metadata"]["name"]): _pod_spec(item)
        for item in items
        if item["kind"] in {"Deployment", "CronJob"}
    }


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


def _duration_seconds(raw: str) -> int:
    match = DURATION_RE.fullmatch(raw)
    assert match is not None, f"unrecognized duration {raw!r}"
    value, unit = int(match.group(1)), match.group(2)
    return value * {"s": 1, "m": 60, "h": 3600}[unit]


def _resolve_container_file(pod_spec: dict[str, Any], container: dict[str, Any], file_path: str) -> ResolvedFile:
    """Resolve an absolute path inside ``container`` through its ``volumeMounts`` and pod ``volumes``."""
    target = posixpath.normpath(file_path)
    assert posixpath.isabs(target), f"expected absolute path, got {file_path!r}"

    matching_mounts: list[tuple[int, dict[str, Any], str]] = []
    for mount in container.get("volumeMounts", []):
        mount_path = posixpath.normpath(mount["mountPath"])
        if target == mount_path and "subPath" in mount:
            matching_mounts.append((len(mount_path), mount, mount["subPath"]))
        elif target.startswith(mount_path.rstrip("/") + "/"):
            rel_path = posixpath.relpath(target, mount_path)
            if "subPath" in mount:
                rel_path = posixpath.join(mount["subPath"], rel_path)
            matching_mounts.append((len(mount_path), mount, rel_path))

    assert matching_mounts, f"container {container['name']!r} has no volumeMount covering {file_path!r}"
    _, best_mount, rel_path = max(matching_mounts, key=lambda entry: entry[0])

    volumes = {vol["name"]: vol for vol in pod_spec.get("volumes", [])}
    volume_name = best_mount["name"]
    assert volume_name in volumes, f"volumeMount {volume_name!r} has no matching pod volume"
    volume = volumes[volume_name]
    read_only = bool(best_mount.get("readOnly", False))

    if "secret" in volume:
        secret = volume["secret"]
        default_mode = secret.get("defaultMode")
        if "items" in secret:
            for item in secret["items"]:
                if posixpath.normpath(item["path"]) == rel_path:
                    return ResolvedFile(
                        "secret", secret["secretName"], item["key"], volume_name, read_only, default_mode
                    )
            raise AssertionError(f"secret volume {volume_name!r} does not project {rel_path!r} for {file_path!r}")
        return ResolvedFile("secret", secret["secretName"], rel_path, volume_name, read_only, default_mode)

    if "projected" in volume:
        projected = volume["projected"]
        default_mode = projected.get("defaultMode")
        for source in projected.get("sources", []):
            if "secret" in source:
                secret = source["secret"]
                for item in secret.get("items", []):
                    if posixpath.normpath(item["path"]) == rel_path:
                        return ResolvedFile("secret", secret["name"], item["key"], volume_name, read_only, default_mode)
            elif "serviceAccountToken" in source:
                token = source["serviceAccountToken"]
                if posixpath.normpath(token["path"]) == rel_path:
                    return ResolvedFile(
                        "serviceAccountToken",
                        str(token.get("audience", "")),
                        rel_path,
                        volume_name,
                        read_only,
                        default_mode,
                    )
        raise AssertionError(f"projected volume {volume_name!r} does not project {rel_path!r} for {file_path!r}")

    if "emptyDir" in volume:
        return ResolvedFile("emptyDir", volume_name, rel_path, volume_name, read_only, None)

    raise AssertionError(f"unsupported volume type for {volume_name!r} backing {file_path!r}")


def _mounted_files_under(pod_spec: dict[str, Any], container: dict[str, Any], directory: str) -> dict[str, ResolvedFile]:
    """Return every secret file actually mounted inside ``container`` under ``directory``."""
    prefix = posixpath.normpath(directory)
    volumes = {vol["name"]: vol for vol in pod_spec.get("volumes", [])}
    mounted: dict[str, ResolvedFile] = {}
    for mount in container.get("volumeMounts", []):
        mount_path = posixpath.normpath(mount["mountPath"])
        if mount_path != prefix and not mount_path.startswith(prefix + "/"):
            continue
        volume = volumes[mount["name"]]
        if "projected" in volume:
            for source in volume["projected"].get("sources", []):
                if "secret" in source:
                    for item in source["secret"].get("items", []):
                        full_path = posixpath.join(mount_path, item["path"])
                        mounted[full_path] = _resolve_container_file(pod_spec, container, full_path)
        elif "secret" in volume:
            for item in volume["secret"].get("items", []):
                full_path = posixpath.join(mount_path, item["path"])
                mounted[full_path] = _resolve_container_file(pod_spec, container, full_path)
    return mounted


def test_non_root_security_context_namespace_and_provisioned_secrets() -> None:
    items = _load_manifest_items()
    by_key = _index_items(items)
    pod_specs = _pod_specs(items)
    assert set(pod_specs) == {
        ("Deployment", "marina"),
        ("Deployment", "marina-public-applets"),
        ("CronJob", "marina-hourly"),
        ("CronJob", "marina-evaldash"),
    }

    for item in items:
        assert item["metadata"]["namespace"] == MARINA_NAMESPACE
    assert not any(kind == "Secret" for kind, _ in by_key)
    assert not any(kind in {"ClusterIssuer", "ClusterRole", "ClusterRoleBinding"} for kind, _ in by_key)

    provisioned_secrets = {
        doc["spec"]["destination"]["name"] for (kind, _), doc in by_key.items() if kind == "VaultStaticSecret"
    } | {doc["spec"]["secretName"] for (kind, _), doc in by_key.items() if kind == "Certificate"}

    for (kind, name), pod in pod_specs.items():
        assert pod.get("automountServiceAccountToken") is False, f"{kind}/{name} must disable default SA token"
        sc = pod.get("securityContext") or {}
        assert sc.get("runAsNonRoot") is True, f"{kind}/{name} must run as non-root"
        assert isinstance(sc.get("runAsUser"), int) and sc["runAsUser"] > 0
        assert sc.get("runAsGroup") == sc["runAsUser"]
        assert sc.get("fsGroup") == sc["runAsUser"]
        assert sc.get("seccompProfile") == {"type": "RuntimeDefault"}

        for container in [*pod.get("initContainers", []), *pod["containers"]]:
            csc = container.get("securityContext") or {}
            assert csc.get("allowPrivilegeEscalation") is False
            assert csc.get("capabilities") == {"drop": ["ALL"]}
            for env in container.get("env", []):
                secret_ref = (env.get("valueFrom") or {}).get("secretKeyRef")
                if secret_ref is not None:
                    secret_name = secret_ref["name"]
                    msg = f"{kind}/{name} env {env['name']} references unprovisioned secret {secret_name!r}"
                    assert secret_name in provisioned_secrets, msg

        for volume in pod.get("volumes", []):
            if "secret" in volume:
                assert volume["secret"]["secretName"] in provisioned_secrets
            for source in (volume.get("projected") or {}).get("sources", []):
                if "secret" in source:
                    assert source["secret"]["name"] in provisioned_secrets


def test_least_privilege_rbac_and_client_certificates() -> None:
    by_key = _index_items(_load_manifest_items())

    # No Role may grant batch/jobs creation (prevents SA/secret escalation from web workloads).
    for (kind, name), doc in by_key.items():
        if kind != "Role":
            continue
        for rule in doc.get("rules", []):
            has_batch_jobs = "batch" in rule.get("apiGroups", []) and "jobs" in rule.get("resources", [])
            assert not has_batch_jobs, f"Role/{name} must not grant batch/jobs access"
            assert rule.get("resources") == ["serviceaccounts/token"]
            assert rule.get("verbs") == ["create"]

    marina_container = _container_by_name(_pod_spec(by_key[("Deployment", "marina")]), "marina")
    assert "EVALDASH_K8S_CRONJOB" not in _env_map(marina_container)

    # Every Certificate must target a manifest Issuer, issue client-auth certs, and renew before expiry.
    issuers = {name for kind, name in by_key if kind == "Issuer"}
    certificates = [doc["spec"] for (kind, _), doc in by_key.items() if kind == "Certificate"]
    assert certificates
    for cert in certificates:
        assert cert["issuerRef"]["kind"] == "Issuer"
        assert cert["issuerRef"]["name"] in issuers
        assert "client auth" in cert["usages"]
        assert _duration_seconds(cert["renewBefore"]) < _duration_seconds(cert["duration"])
        assert by_key[("ServiceAccount", "cert-manager-pg-client")]["automountServiceAccountToken"] is False


def test_container_mounts_resolve_every_required_secret_cert_and_credential_file() -> None:
    by_key = _index_items(_load_manifest_items())
    certs_by_secret = {
        doc["spec"]["secretName"]: doc["spec"] for (kind, _), doc in by_key.items() if kind == "Certificate"
    }
    vss_by_secret = {
        doc["spec"]["destination"]["name"]: doc["spec"]
        for (kind, _), doc in by_key.items()
        if kind == "VaultStaticSecret"
    }

    workloads = [
        ("Deployment", "marina", "marina", DEFAULT_SERVICE_ROLE, "marin-postgres-rw", True),
        ("Deployment", "marina-public-applets", "marina-public-applets", "marina_public_ro", "marin-postgres-ro", True),
        ("CronJob", "marina-hourly", "marina-hourly", DEFAULT_SERVICE_ROLE, "marin-postgres-rw", False),
        ("CronJob", "marina-evaldash", "marina-evaldash", DEFAULT_SERVICE_ROLE, "marin-postgres-rw", True),
    ]
    for kind, name, container_name, expected_user, expected_host_prefix, expects_s3_creds in workloads:
        pod = _pod_spec(by_key[(kind, name)])
        container = _container_by_name(pod, container_name)
        env = _env_map(container)

        # Sensitive file-only secrets must never be injected as container env vars.
        assert FILE_ONLY_SECRETS.isdisjoint(env), f"{kind}/{name} leaks file-only secret via env"

        parsed_db = urlparse(env["MARINA_DATABASE_URL"]["value"])
        assert parsed_db.scheme == "postgresql"
        assert parsed_db.username == expected_user
        assert parsed_db.password is None, f"{kind}/{name} embeds a static DB password"
        assert parsed_db.hostname == f"{expected_host_prefix}.postgres.svc.cluster.local"

        # Resolve CA bundle, client cert, and client key THROUGH the container's volumeMounts.
        ca_file = _resolve_container_file(pod, container, env["MARINA_DATABASE_SSLROOTCERT"]["value"])
        assert ca_file.kind == "secret"
        assert ca_file.read_only is True
        assert ca_file.source in vss_by_secret
        assert ca_file.key == "ca.crt"

        cert_file = _resolve_container_file(pod, container, env["MARINA_DATABASE_SSLCERT"]["value"])
        key_file = _resolve_container_file(pod, container, env["MARINA_DATABASE_SSLKEY"]["value"])
        for tls_file, expected_key in ((cert_file, "tls.crt"), (key_file, "tls.key")):
            assert tls_file.kind == "secret"
            assert tls_file.read_only is True
            assert tls_file.default_mode == EXPECTED_SECRET_MODE
            assert tls_file.key == expected_key
            assert tls_file.source in certs_by_secret
            assert certs_by_secret[tls_file.source]["commonName"] == parsed_db.username

        if expects_s3_creds:
            aws_creds = _resolve_container_file(pod, container, env["AWS_SHARED_CREDENTIALS_FILE"]["value"])
            assert aws_creds.kind == "emptyDir"
            assert aws_creds.read_only is True

            cred_containers = [
                c
                for c in [*pod.get("initContainers", []), *pod["containers"]]
                if c["name"].startswith("cw-marina-creds-")
            ]
            assert cred_containers, f"{kind}/{name} declares AWS_SHARED_CREDENTIALS_FILE without a creds sidecar/init"
            for cred_container in cred_containers:
                output_arg = next(
                    arg.split("=", 1)[1] for arg in cred_container["command"] if arg.startswith("--output-file=")
                )
                writer_file = _resolve_container_file(pod, cred_container, output_arg)
                assert writer_file.kind == "emptyDir"
                assert writer_file.volume_name == aws_creds.volume_name
                assert writer_file.key == aws_creds.key
                assert writer_file.read_only is False

                sa_token = _resolve_container_file(
                    pod, cred_container, "/var/run/secrets/kubernetes.io/serviceaccount/token"
                )
                assert sa_token.kind == "serviceAccountToken"
                assert sa_token.source == "vault"
                assert sa_token.read_only is True

    # Verify each workload mounts ONLY the /run/rigging/secrets files it is authorized to read.
    marina_pod = _pod_spec(by_key[("Deployment", "marina")])
    marina_rigging = _mounted_files_under(marina_pod, _container_by_name(marina_pod, "marina"), "/run/rigging/secrets")
    assert set(marina_rigging) == {
        "/run/rigging/secrets/FINELOG_SIGNING_KEY",
        "/run/rigging/secrets/IRIS_CF_ACCESS_CLIENT_SECRET",
    }
    for resolved in marina_rigging.values():
        assert resolved.read_only is True
        assert resolved.default_mode == EXPECTED_SECRET_MODE

    hourly_pod = _pod_spec(by_key[("CronJob", "marina-hourly")])
    hourly_rigging = _mounted_files_under(
        hourly_pod, _container_by_name(hourly_pod, "marina-hourly"), "/run/rigging/secrets"
    )
    assert set(hourly_rigging) == {"/run/rigging/secrets/MARINMIRROR_TOKEN"}
    hourly_token = hourly_rigging["/run/rigging/secrets/MARINMIRROR_TOKEN"]
    assert hourly_token.read_only is True
    assert hourly_token.default_mode == EXPECTED_SECRET_MODE
    assert vss_by_secret[hourly_token.source]["path"] == "marina/marinmirror"

    public_pod = _pod_spec(by_key[("Deployment", "marina-public-applets")])
    assert (
        _mounted_files_under(public_pod, _container_by_name(public_pod, "marina-public-applets"), "/run/rigging/secrets")
        == {}
    )
    evaldash_pod = _pod_spec(by_key[("CronJob", "marina-evaldash")])
    assert (
        _mounted_files_under(evaldash_pod, _container_by_name(evaldash_pod, "marina-evaldash"), "/run/rigging/secrets")
        == {}
    )


def test_marina_public_applets_isolation() -> None:
    by_key = _index_items(_load_manifest_items())
    pod = _pod_spec(by_key[("Deployment", "marina-public-applets")])

    assert pod["serviceAccountName"] == "marina-public-applets"

    cred_containers = [
        container
        for container in [*pod.get("initContainers", []), *pod["containers"]]
        if container["name"].startswith("cw-marina-creds-")
    ]
    assert len(cred_containers) == 2
    for creds_container in cred_containers:
        assert "--role=cw-marina-public-ro" in creds_container["command"]
        assert "--role=cw-marina" not in creds_container["command"]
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


def test_cronjobs_match_runtime_toml_and_least_privilege_identities() -> None:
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

    hourly_env = _env_map(_container_by_name(_pod_spec(by_key[("CronJob", "marina-hourly")]), "marina-hourly"))
    assert "MARINA_FINELOG_URL" not in hourly_env
    assert "FINELOG_SIGNING_ISSUER" not in hourly_env


def test_deployments_parse_via_marina_config_and_match_ingresses(monkeypatch: pytest.MonkeyPatch) -> None:
    by_key = _index_items(_load_manifest_items())

    iris_prod = yaml.safe_load(IRIS_PROD_CONFIG_PATH.read_text(encoding="utf-8"))
    expected_cf_team_domain = iris_prod["auth"]["cf_access"]["team_domain"]

    marina_container = _container_by_name(_pod_spec(by_key[("Deployment", "marina")]), "marina")
    auth_env = _env_literals(
        marina_container,
        secret_placeholders={"MARINA_CF_ACCESS_AUDIENCE": "aud-test-marina"},
    )
    monkeypatch.setattr("os.environ", dict(auth_env))
    auth_config = MarinaConfig.from_env()
    assert auth_config.surface is MarinaSurface.AUTHENTICATED
    assert auth_config.has_edge_auth is True
    assert auth_config.cf_access is not None
    assert auth_config.cf_access.team_domain == expected_cf_team_domain
    assert auth_config.require_registered_apps is True
    assert auth_config.canonical_origin is not None
    assert auth_config.applet_origin is not None
    assert auth_config.public_applet_origin is not None
    assert reserved_applet_hosts(auth_config).isdisjoint(auth_config.applet_domains)

    public_container = _container_by_name(
        _pod_spec(by_key[("Deployment", "marina-public-applets")]), "marina-public-applets"
    )
    public_env = _env_literals(public_container)
    monkeypatch.setattr("os.environ", dict(public_env))
    public_config = MarinaConfig.from_env()
    assert public_config.surface is MarinaSurface.PUBLIC_APPLETS
    assert public_config.has_edge_auth is False
    assert public_config.require_registered_apps is False
    assert public_config.public_applet_origin == auth_config.public_applet_origin
    assert public_config.applet_domains
    assert public_config.applet_domains <= auth_config.applet_domains
    assert public_config.applet_operators == frozenset()
    assert reserved_applet_hosts(public_config).isdisjoint(public_config.applet_domains)

    for container in (marina_container, public_container):
        port_names = {port["name"] for port in container.get("ports", [])}
        for probe_name in ("readinessProbe", "livenessProbe"):
            http_get = container[probe_name]["httpGet"]
            assert http_get["path"] == "/healthz"
            assert http_get["port"] in port_names

    # Verify Cloudflare-only middleware and internal consistency between config origins/domains and Ingresses.
    middleware_name = "marina-cloudflare-only"
    middleware = by_key[("Middleware", middleware_name)]
    middleware_ref = f"{MARINA_NAMESPACE}-{middleware_name}@kubernetescrd"
    networks = [ipaddress.ip_network(cidr, strict=True) for cidr in middleware["spec"]["ipAllowList"]["sourceRange"]]
    assert any(net.version == 4 for net in networks)
    assert any(net.version == 6 for net in networks)

    canonical_host = urlparse(auth_config.canonical_origin).hostname
    applet_origin_host = urlparse(auth_config.applet_origin).hostname
    public_origin_host = urlparse(public_config.public_applet_origin).hostname
    assert canonical_host is not None and applet_origin_host is not None and public_origin_host is not None

    expected_auth_hosts = {
        canonical_host,
        applet_origin_host,
        *auth_config.host_apps.keys(),
        *(auth_config.applet_domains - public_config.applet_domains),
    }
    expected_public_hosts = {
        public_origin_host,
        *public_config.applet_domains,
    }
    assert expected_auth_hosts.isdisjoint(expected_public_hosts)

    for ingress_name, expected_hosts, expected_service in (
        ("marina-auth", expected_auth_hosts, "marina"),
        ("marina-public", expected_public_hosts, "marina-public-applets"),
    ):
        ingress = by_key[("Ingress", ingress_name)]
        service = by_key[("Service", expected_service)]
        service_ports = {port["port"] for port in service["spec"]["ports"]}

        annotations = ingress["metadata"]["annotations"]
        assert annotations["traefik.ingress.kubernetes.io/router.middlewares"] == middleware_ref
        assert ingress["spec"]["ingressClassName"] == "traefik"

        tls_hosts = {host for entry in ingress["spec"]["tls"] for host in entry["hosts"]}
        rule_hosts = {rule["host"] for rule in ingress["spec"]["rules"]}
        assert rule_hosts == expected_hosts
        assert tls_hosts == rule_hosts

        for rule in ingress["spec"]["rules"]:
            paths = rule["http"]["paths"]
            assert len(paths) == 1
            backend = paths[0]["backend"]["service"]
            assert backend["name"] == expected_service
            assert backend["port"]["number"] in service_ports
