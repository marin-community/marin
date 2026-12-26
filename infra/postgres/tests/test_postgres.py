# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the CoreWeave CloudNativePG PostgreSQL stack."""

from pathlib import Path
from typing import Any

import pulumi
import pulumi_kubernetes as k8s
import pytest
import yaml
from cluster import (  # pyrefly: ignore[missing-import]
    BARMAN_PLUGIN_CHART,
    BARMAN_PLUGIN_IMAGE_TAG,
    BARMAN_PLUGIN_NAME,
    BARMAN_PLUGIN_ROLE_NAME,
    BARMAN_PLUGIN_ROLEBINDING_NAME,
    BARMAN_PLUGIN_SERVICE_ACCOUNT,
    BARMAN_PLUGIN_SIDECAR_IMAGE_TAG,
    BARMAN_S3_SECRET_NAME,
    CERT_MANAGER_CONTROLLER_SA,
    CERT_MANAGER_NAMESPACE,
    CERT_MANAGER_PKI_SA,
    CERT_MANAGER_TOKEN_ROLE_NAME,
    CNPG_RELOAD_LABEL_KEY,
    CONTROL_PLANE_LABEL_KEY,
    CONTROL_PLANE_LABEL_VALUE,
    HOSTNAME_TOPOLOGY_KEY,
    K8S_NAMESPACE_NAME_LABEL,
    MARINA_APPLETS_GROUP,
    MARINA_PUBLIC_READER_GROUP,
    OBJECT_STORE_NAME,
    POSTGRES_CLUSTER_NAME,
    POSTGRES_NAMESPACE,
    POSTGRES_PKI_VAULT_ROLE,
    POSTGRES_REPLICATION_ISSUER_NAME,
    POSTGRES_REPLICATION_PKI_PATH,
    POSTGRES_SERVER_ISSUER_NAME,
    POSTGRES_SERVER_PKI_PATH,
    POSTGRES_SERVICE_ACCOUNT,
    POSTGRES_VAULT_AUTH_NAME,
    POSTGRES_VAULT_ROLE,
    RACK_TOPOLOGY_KEY,
    REPLICATION_TLS_SECRET_NAME,
    SCHEDULED_BACKUP_NAME,
    SERVER_TLS_SECRET_NAME,
    PostgresClusterStack,
    PostgresStackArgs,
    build_cnpg_operator_helm_values,
    make_scope_cnpg_operator,
)
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks

POSTGRES_DIR = Path(__file__).resolve().parents[1]


class _RecordingMocks(Mocks):
    def __init__(self) -> None:
        self.resources: list[MockResourceArgs] = []

    def new_resource(self, args: MockResourceArgs) -> tuple[str | None, dict[Any, Any]]:
        self.resources.append(args)
        return f"{args.name}-id", dict(args.inputs)

    def call(self, args: MockCallArgs) -> tuple[dict[Any, Any], list[tuple[str, str]] | None]:
        return dict(args.args), []


def _load_checked_in_stack_args() -> PostgresStackArgs:
    raw = yaml.safe_load((POSTGRES_DIR / "Pulumi.cw-us-east-02a.yaml").read_text(encoding="utf-8"))
    return PostgresStackArgs.from_config_mapping(raw["config"])


def _index_resources(mocks: _RecordingMocks) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
    by_kind_and_name: dict[tuple[str, str], dict[str, Any]] = {}
    helm_releases: dict[str, dict[str, Any]] = {}
    for resource in mocks.resources:
        if resource.typ == "kubernetes:helm.sh/v3:Release":
            helm_releases[resource.inputs["chart"]] = resource.inputs
            continue
        metadata = resource.inputs.get("metadata") or {}
        kind = resource.inputs.get("kind") or resource.typ.rsplit(":", 1)[-1]
        if metadata.get("name"):
            by_kind_and_name[(kind, metadata["name"])] = resource.inputs
    return by_kind_and_name, helm_releases


@pulumi.runtime.test
def test_postgres_namespaced_dual_ca_issuers_and_passwordless_roles() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    k8s_provider = k8s.Provider("k8s-test", kubeconfig="", context="marin-gpu_US-EAST-02A")
    stack = PostgresClusterStack("marin-postgres", _load_checked_in_stack_args(), k8s_provider=k8s_provider)

    def _assert_auth(_ids: list[object]) -> None:
        by_kind_and_name, _ = _index_resources(mocks)

        # Zero cluster-wide OpenBao PKI ClusterIssuers; TokenRequest RBAC restricted to one SA.
        assert not any(kind == "ClusterIssuer" for kind, _ in by_kind_and_name)
        pki_sa = by_kind_and_name[("ServiceAccount", CERT_MANAGER_PKI_SA)]
        assert pki_sa["automountServiceAccountToken"] is False

        token_role = by_kind_and_name[("Role", CERT_MANAGER_TOKEN_ROLE_NAME)]
        assert token_role["rules"] == [
            {
                "apiGroups": [""],
                "resources": ["serviceaccounts/token"],
                "resourceNames": [CERT_MANAGER_PKI_SA],
                "verbs": ["create"],
            }
        ]
        token_rb = by_kind_and_name[("RoleBinding", CERT_MANAGER_TOKEN_ROLE_NAME)]
        assert token_rb["subjects"] == [
            {
                "kind": "ServiceAccount",
                "name": CERT_MANAGER_CONTROLLER_SA,
                "namespace": CERT_MANAGER_NAMESPACE,
            }
        ]

        # Two namespace-scoped Issuers hitting cryptographically independent OpenBao PKI mounts.
        server_issuer = by_kind_and_name[("Issuer", POSTGRES_SERVER_ISSUER_NAME)]
        repl_issuer = by_kind_and_name[("Issuer", POSTGRES_REPLICATION_ISSUER_NAME)]
        for issuer, expected_path in (
            (server_issuer, POSTGRES_SERVER_PKI_PATH),
            (repl_issuer, POSTGRES_REPLICATION_PKI_PATH),
        ):
            assert issuer["apiVersion"] == "cert-manager.io/v1"
            vault_cfg = issuer["spec"]["vault"]
            assert vault_cfg["path"] == expected_path
            k8s_auth = vault_cfg["auth"]["kubernetes"]
            assert k8s_auth["role"] == POSTGRES_PKI_VAULT_ROLE
            assert k8s_auth["serviceAccountRef"] == {"name": CERT_MANAGER_PKI_SA, "audiences": ["vault"]}

        # ServerAuth-only server certificate and ClientAuth-only streaming_replica certificate.
        server_cert = by_kind_and_name[("Certificate", SERVER_TLS_SECRET_NAME)]["spec"]
        assert server_cert["issuerRef"] == {"name": POSTGRES_SERVER_ISSUER_NAME, "kind": "Issuer"}
        assert server_cert["duration"] == "72h"
        assert server_cert["renewBefore"] == "24h"
        assert server_cert["usages"] == ["server auth"]
        assert "client auth" not in server_cert["usages"]
        assert server_cert["secretTemplate"] == {"labels": {CNPG_RELOAD_LABEL_KEY: "true"}}
        assert set(server_cert["dnsNames"]) == {
            "marin-postgres-rw.postgres.svc.cluster.local",
            "marin-postgres-ro.postgres.svc.cluster.local",
            "marin-postgres-r.postgres.svc.cluster.local",
            "marin-postgres-rw.postgres.svc",
            "marin-postgres-ro.postgres.svc",
            "marin-postgres-r.postgres.svc",
        }

        repl_cert = by_kind_and_name[("Certificate", REPLICATION_TLS_SECRET_NAME)]["spec"]
        assert repl_cert["issuerRef"] == {"name": POSTGRES_REPLICATION_ISSUER_NAME, "kind": "Issuer"}
        assert repl_cert["duration"] == "72h"
        assert repl_cert["renewBefore"] == "24h"
        assert repl_cert["commonName"] == "streaming_replica"
        assert repl_cert["usages"] == ["client auth"]
        assert "server auth" not in repl_cert["usages"]
        assert repl_cert["secretTemplate"] == {"labels": {CNPG_RELOAD_LABEL_KEY: "true"}}

        # CNPG trusts independent CAs: server certs from pki_int/ cannot authenticate as clients.
        cluster_spec = by_kind_and_name[("Cluster", POSTGRES_CLUSTER_NAME)]["spec"]
        certs = cluster_spec["certificates"]
        assert certs == {
            "serverTLSSecret": SERVER_TLS_SECRET_NAME,
            "serverCASecret": SERVER_TLS_SECRET_NAME,
            "clientCASecret": REPLICATION_TLS_SECRET_NAME,
            "replicationTLSSecret": REPLICATION_TLS_SECRET_NAME,
        }
        assert certs["clientCASecret"] != certs["serverCASecret"]

        # Only Barman S3 credentials sync via VSO; zero superuser secrets, inline K8s Secrets, or app DB passwords.
        assert ("ServiceAccount", POSTGRES_SERVICE_ACCOUNT) in by_kind_and_name
        vault_auth = by_kind_and_name[("VaultAuth", POSTGRES_VAULT_AUTH_NAME)]
        assert vault_auth["spec"]["vaultConnectionRef"] == "openbao/default"
        assert vault_auth["spec"]["kubernetes"]["role"] == POSTGRES_VAULT_ROLE

        expected_vss: dict[str, tuple[str, str]] = {
            "postgres-barman-s3": ("postgres/barman-s3", "Opaque"),
        }
        actual_vss = {name: doc for (kind, name), doc in by_kind_and_name.items() if kind == "VaultStaticSecret"}
        assert set(actual_vss.keys()) == set(expected_vss.keys())
        assert "postgres-superuser" not in actual_vss
        for secret_name, (expected_path, expected_type) in expected_vss.items():
            vss = actual_vss[secret_name]
            assert vss["spec"]["path"] == expected_path
            assert vss["spec"]["destination"]["type"] == expected_type
            assert vss["spec"]["destination"]["labels"] == {CNPG_RELOAD_LABEL_KEY: "true"}
            assert "data" not in vss
            assert "stringData" not in vss
        assert not any(kind == "Secret" for kind, _ in by_kind_and_name)

        # Superuser network login is disabled; application roles are passwordless and non-privileged.
        assert cluster_spec["enableSuperuserAccess"] is False
        assert "superuserSecret" not in cluster_spec
        managed_roles = cluster_spec["managed"]["roles"]
        role_names = [role["name"] for role in managed_roles]
        roles_by_name = {role["name"]: role for role in managed_roles}
        assert set(roles_by_name.keys()) == {
            "marina",
            MARINA_PUBLIC_READER_GROUP,
            "marina_public_ro",
            "grafana",
            "codehealth",
            "marina_human_ro",
        }
        # The NOLOGIN group role must precede `marina_public_ro` so CNPG creates it before applying `inRoles`.
        assert role_names.index(MARINA_PUBLIC_READER_GROUP) < role_names.index("marina_public_ro")

        for role in managed_roles:
            assert "passwordSecret" not in role
            assert role["ensure"] == "present"
            assert role["inherit"] is True
            assert role["superuser"] is False
            assert role["createrole"] is False
            assert role["createdb"] is False
            assert "pg_read_all_data" not in role.get("inRoles", [])
            assert "pg_read_all_stats" not in role.get("inRoles", [])

        public_reader_group = roles_by_name[MARINA_PUBLIC_READER_GROUP]
        assert public_reader_group["login"] is False
        assert "inRoles" not in public_reader_group

        for login_role_name in ("marina", "marina_public_ro", "grafana", "codehealth", "marina_human_ro"):
            assert roles_by_name[login_role_name]["login"] is True

        assert roles_by_name["marina"]["inRoles"] == [MARINA_APPLETS_GROUP]
        assert MARINA_APPLETS_GROUP not in roles_by_name
        assert roles_by_name["marina_public_ro"]["inRoles"] == [MARINA_PUBLIC_READER_GROUP]
        for other_role_name in ("grafana", "codehealth", "marina_human_ro"):
            assert "inRoles" not in roles_by_name[other_role_name]

    return pulumi.Output.all(
        stack.cluster.id,
        stack.pki_service_account.id,
        stack.pki_token_request_role.id,
        stack.pki_token_request_rolebinding.id,
        stack.server_tls_issuer.id,
        stack.replication_tls_issuer.id,
        stack.server_tls_certificate.id,
        stack.replication_tls_certificate.id,
        *(s.id for s in stack.vault_static_secrets.values()),
    ).apply(_assert_auth)


@pulumi.runtime.test
def test_postgres_cluster_enforces_shared_vast_quorum_mtls_hba_and_protection() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    protected_by_name: dict[str, bool | None] = {}
    retained_by_name: dict[str, bool | None] = {}

    def _record_opts(args: pulumi.ResourceTransformationArgs) -> pulumi.ResourceTransformationResult | None:
        protected_by_name[args.name] = args.opts.protect
        retained_by_name[args.name] = args.opts.retain_on_delete
        return None

    k8s_provider = k8s.Provider("k8s-test", kubeconfig="", context="marin-gpu_US-EAST-02A")
    stack = PostgresClusterStack(
        "marin-postgres",
        _load_checked_in_stack_args(),
        k8s_provider=k8s_provider,
        opts=pulumi.ResourceOptions(transformations=[_record_opts]),
    )

    def _assert_cluster(_ids: list[object]) -> None:
        by_kind_and_name, _ = _index_resources(mocks)
        cluster = by_kind_and_name[("Cluster", POSTGRES_CLUSTER_NAME)]
        assert protected_by_name["postgres-cluster"] is True
        assert retained_by_name["postgres-cluster"] is True

        spec = cluster["spec"]
        assert spec["instances"] == 3
        assert spec["storage"]["storageClass"] == "shared-vast"
        assert spec["walStorage"]["storageClass"] == "shared-vast"

        affinity = spec["affinity"]
        assert affinity["nodeSelector"] == {CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE}
        assert affinity["enablePodAntiAffinity"] is True
        assert affinity["podAntiAffinityType"] == "required"
        assert affinity["topologyKey"] == HOSTNAME_TOPOLOGY_KEY
        rack_terms = affinity["additionalPodAntiAffinity"]["preferredDuringSchedulingIgnoredDuringExecution"]
        assert any(term["podAffinityTerm"]["topologyKey"] == RACK_TOPOLOGY_KEY for term in rack_terms)

        pg = spec["postgresql"]
        assert pg["synchronous"] == {
            "method": "any",
            "number": 1,
            "dataDurability": "required",
            "failoverQuorum": True,
        }
        pg_hba = pg["pg_hba"]
        assert "hostssl all all 0.0.0.0/0 cert" not in pg_hba
        assert "hostssl all all ::/0 cert" not in pg_hba
        assert not any("scram-sha-256" in rule for rule in pg_hba)
        assert not any(" postgres " in rule for rule in pg_hba)
        assert pg_hba == [
            "hostnossl all all 0.0.0.0/0 reject",
            "hostnossl all all ::/0 reject",
            "hostssl marina marina 0.0.0.0/0 cert",
            "hostssl marina marina ::/0 cert",
            "hostssl marina marina_public_ro 0.0.0.0/0 cert",
            "hostssl marina marina_public_ro ::/0 cert",
            "hostssl marina marina_human_ro 0.0.0.0/0 cert",
            "hostssl marina marina_human_ro ::/0 cert",
            "hostssl grafana grafana 0.0.0.0/0 cert",
            "hostssl grafana grafana ::/0 cert",
            "hostssl context codehealth 0.0.0.0/0 cert",
            "hostssl context codehealth ::/0 cert",
            "hostssl context marina_human_ro 0.0.0.0/0 cert",
            "hostssl context marina_human_ro ::/0 cert",
            "hostssl all all 0.0.0.0/0 reject",
            "hostssl all all ::/0 reject",
        ]

        expected_db_owners = {"marina": "marina", "context": "codehealth", "grafana": "grafana"}
        for db_name, expected_owner in expected_db_owners.items():
            db = by_kind_and_name[("Database", db_name)]
            assert db["spec"]["owner"] == expected_owner
            assert db["spec"]["databaseReclaimPolicy"] == "retain"
            assert protected_by_name[f"database-{db_name}"] is True
            assert retained_by_name[f"database-{db_name}"] is True

        marina_db = by_kind_and_name[("Database", "marina")]
        assert {"name": "vector", "ensure": "present"} in marina_db["spec"]["extensions"]

    return pulumi.Output.all(stack.cluster.id, *(db.id for db in stack.databases.values())).apply(_assert_cluster)


@pulumi.runtime.test
def test_barman_object_store_and_scheduled_backup_configure_virtual_s3_pitr() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    k8s_provider = k8s.Provider("k8s-test", kubeconfig="", context="marin-gpu_US-EAST-02A")
    stack = PostgresClusterStack("marin-postgres", _load_checked_in_stack_args(), k8s_provider=k8s_provider)

    def _assert_backups(_ids: list[object]) -> None:
        by_kind_and_name, helm_releases = _index_resources(mocks)

        barman_release = helm_releases[BARMAN_PLUGIN_CHART]
        assert barman_release["namespace"] == POSTGRES_NAMESPACE
        barman_values = barman_release["values"]
        assert barman_values["nodeSelector"] == {CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE}
        assert barman_values["rbac"] == {"create": False}
        assert barman_values["additionalEnv"] == [{"name": "WATCH_NAMESPACE", "value": POSTGRES_NAMESPACE}]
        assert barman_values["image"]["tag"] == BARMAN_PLUGIN_IMAGE_TAG
        assert "@sha256:" in barman_values["image"]["tag"]
        assert barman_values["sidecarImage"]["tag"] == BARMAN_PLUGIN_SIDECAR_IMAGE_TAG
        assert "@sha256:" in barman_values["sidecarImage"]["tag"]

        # Zero cluster-wide RBAC for plugin-barman-cloud; Role + RoleBinding are namespace-scoped in postgres,
        # and Secret access is read-only and pinned strictly to postgres-barman-s3.
        assert not any(kind in {"ClusterRole", "ClusterRoleBinding"} for kind, _ in by_kind_and_name)
        barman_role = by_kind_and_name[("Role", BARMAN_PLUGIN_ROLE_NAME)]
        assert barman_role["metadata"]["namespace"] == POSTGRES_NAMESPACE
        secret_rules = [rule for rule in barman_role["rules"] if "secrets" in rule["resources"]]
        assert secret_rules == [
            {
                "apiGroups": [""],
                "resources": ["secrets"],
                "resourceNames": [BARMAN_S3_SECRET_NAME],
                "verbs": ["get", "list", "watch"],
            }
        ]
        barman_rb = by_kind_and_name[("RoleBinding", BARMAN_PLUGIN_ROLEBINDING_NAME)]
        assert barman_rb["metadata"]["namespace"] == POSTGRES_NAMESPACE
        assert barman_rb["roleRef"] == {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": BARMAN_PLUGIN_ROLE_NAME,
        }
        assert barman_rb["subjects"] == [
            {
                "kind": "ServiceAccount",
                "name": BARMAN_PLUGIN_SERVICE_ACCOUNT,
                "namespace": POSTGRES_NAMESPACE,
            }
        ]

        obj_store = by_kind_and_name[("ObjectStore", OBJECT_STORE_NAME)]
        assert obj_store["apiVersion"] == "barmancloud.cnpg.io/v1"
        assert obj_store["spec"]["retentionPolicy"] == "30d"
        cfg = obj_store["spec"]["configuration"]
        assert cfg["s3AddressingStyle"] == "virtual"
        assert cfg["endpointURL"] == "https://cwobject.com"
        assert cfg["destinationPath"] == "s3://marin-postgres-backups/"
        assert cfg["s3Credentials"]["accessKeyId"] == {"name": BARMAN_S3_SECRET_NAME, "key": "ACCESS_KEY_ID"}
        assert cfg["s3Credentials"]["secretAccessKey"] == {"name": BARMAN_S3_SECRET_NAME, "key": "SECRET_ACCESS_KEY"}

        cluster_plugins = by_kind_and_name[("Cluster", POSTGRES_CLUSTER_NAME)]["spec"]["plugins"]
        assert cluster_plugins == [
            {
                "name": BARMAN_PLUGIN_NAME,
                "isWALArchiver": True,
                "parameters": {"barmanObjectName": OBJECT_STORE_NAME},
            }
        ]

        backup = by_kind_and_name[("ScheduledBackup", SCHEDULED_BACKUP_NAME)]
        assert backup["spec"]["method"] == "plugin"
        assert backup["spec"]["pluginConfiguration"] == {"name": BARMAN_PLUGIN_NAME}
        assert backup["spec"]["target"] == "prefer-standby"
        assert len(backup["spec"]["schedule"].split()) == 6

    return pulumi.Output.all(
        stack.barman_plugin_role.id,
        stack.barman_plugin_rolebinding.id,
        stack.barman_plugin_release.id,
        stack.object_store.id,
        stack.cluster.id,
        stack.scheduled_backup.id,
    ).apply(_assert_backups)


def test_cnpg_operator_scoping_restricts_webhooks_and_cluster_role_to_postgres_namespace() -> None:
    values = build_cnpg_operator_helm_values()
    assert values["config"]["clusterWide"] is False
    assert values["nodeSelector"] == {CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE}

    transform = make_scope_cnpg_operator(POSTGRES_NAMESPACE)
    dummy_opts = pulumi.ResourceOptions()

    for kind in ("MutatingWebhookConfiguration", "ValidatingWebhookConfiguration"):
        webhook_doc: dict[str, Any] = {
            "kind": kind,
            "webhooks": [{"name": "mcluster.cnpg.io"}, {"name": "mbackup.cnpg.io"}],
        }
        transform(webhook_doc, dummy_opts)
        for webhook in webhook_doc["webhooks"]:
            assert webhook["namespaceSelector"] == {"matchLabels": {K8S_NAMESPACE_NAME_LABEL: POSTGRES_NAMESPACE}}

    cluster_role: dict[str, Any] = {
        "kind": "ClusterRole",
        "rules": [
            {"apiGroups": ["admissionregistration.k8s.io"], "resources": ["mutatingwebhookconfigurations"]},
            {"apiGroups": [""], "resources": ["nodes"]},
        ],
    }
    transform(cluster_role, dummy_opts)
    assert cluster_role["rules"][0]["resourceNames"] == [
        "cnpg-mutating-webhook-configuration",
        "cnpg-validating-webhook-configuration",
    ]
    assert "resourceNames" not in cluster_role["rules"][1]


def test_postgres_config_rejects_local_storage_shared_backup_bucket_and_explicit_zero_instances() -> None:
    """CoreWeave CKS wipes node-local NVMe, backups must avoid shared data buckets, and quorum needs >=3 instances."""
    with pytest.raises(ValueError, match="node-local storage"):
        PostgresStackArgs.from_config_mapping({"marin-postgres:storageClass": "local-nvme"})
    with pytest.raises(ValueError, match="shared data bucket"):
        PostgresStackArgs.from_config_mapping(
            {"marin-postgres:backupDestinationPath": "s3://marin-us-east-02a/postgres-backups/"}
        )
    with pytest.raises(ValueError, match="at least 3 instances"):
        PostgresStackArgs.from_config_mapping({"marin-postgres:instances": 0})


def test_ops_docker_images_workflow_builds_scans_and_pushes_postgres_pgvector() -> None:
    """`ops-docker-images.yaml` builds, scans, and pushes `postgres-pgvector:16` on Dockerfile changes."""
    workflow_path = POSTGRES_DIR.parents[1] / ".github" / "workflows" / "ops-docker-images.yaml"
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    # PyYAML (YAML 1.1) parses the bare `on:` key as boolean True.
    triggers = workflow[True]
    assert "infra/postgres/Dockerfile" in triggers["push"]["paths"]

    job = workflow["jobs"]["postgres-pgvector-image"]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["permissions"] == {"contents": "read", "packages": "write"}

    build_step = next(step for step in job["steps"] if step.get("id") == "build-push")
    assert build_step["env"]["IMAGE"] == "ghcr.io/marin-community/postgres-pgvector"
    script = build_step["run"]
    assert "--file infra/postgres/Dockerfile" in script
    assert "--platform linux/amd64" in script
    assert "python -m rigging.image_scan" in script
    assert '--tag "$IMAGE:16"' in script
    assert '--tag "$IMAGE:16-$DATE_TAG"' in script
    assert '--tag "$IMAGE:16-$HASH_TAG"' in script
