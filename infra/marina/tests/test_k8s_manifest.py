# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Security contract tests for the CoreWeave `cw-us-east-02a` Marina Kubernetes manifest."""

from pathlib import Path
from typing import Any

import yaml

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "k8s" / "cw-us-east-02a.yaml"
EXPECTED_UID = 10001
EXPECTED_SECRET_MODE = 0o440


def _load_manifest_items() -> list[dict[str, Any]]:
    doc = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert doc["kind"] == "List"
    return list(doc["items"])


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
