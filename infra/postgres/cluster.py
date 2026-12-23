# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CloudNativePG PostgreSQL 16 + pgvector cluster and Barman S3 PITR on CoreWeave.

Deploys the namespace-scoped CloudNativePG operator, namespace-scoped and
digest-pinned `plugin-barman-cloud` (`>=v0.16.0` for virtual-hosted S3
addressing on `https://cwobject.com` and `WATCH_NAMESPACE` cache scoping),
namespace-scoped cert-manager OpenBao PKI `Issuer`s and dual-CA mTLS
`Certificate`s (`pki_int/sign/postgres-server` for server auth, independent
`pki_pg_client/sign/postgres-replication` for client/replication auth), OpenBao
Vault Secrets Operator (VSO) binding for Barman S3 credentials, Barman
`ObjectStore` targeting the dedicated restricted `marin-postgres-backups`
bucket, a 3-node quorum-replicated PostgreSQL `Cluster` backed by `shared-vast`
PVCs with network superuser login disabled (`enableSuperuserAccess: false`),
passwordless mTLS managed roles, declarative `Database` CRs (`marina`,
`context`, `grafana`), and a `ScheduledBackup`.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import pulumi
import pulumi_kubernetes as k8s

CNPG_CHART_REPO = "https://cloudnative-pg.github.io/charts"
CNPG_OPERATOR_CHART = "cloudnative-pg"
CNPG_OPERATOR_CHART_VERSION = "0.29.1"
CNPG_OPERATOR_IMAGE_TAG = "1.30.1@sha256:923c267ec29636db3bee20f993d0ec4973fa22998e1adad37da79e4d32b5bc07"

# Chart 0.9.0 ships plugin-barman-cloud v0.16.0, which adds `s3AddressingStyle: virtual`
# required by CoreWeave Object Storage (`https://cwobject.com`) and `WATCH_NAMESPACE`
# namespace-scoped informer caching (`internal/cnpgi/operator/manager.go`).
BARMAN_PLUGIN_CHART = "plugin-barman-cloud"
BARMAN_PLUGIN_CHART_VERSION = "0.9.0"
BARMAN_PLUGIN_RELEASE_NAME = "plugin-barman-cloud"
BARMAN_PLUGIN_SERVICE_ACCOUNT = BARMAN_PLUGIN_RELEASE_NAME
BARMAN_PLUGIN_ROLE_NAME = "plugin-barman-cloud"
BARMAN_PLUGIN_ROLEBINDING_NAME = "plugin-barman-cloud-binding"
BARMAN_PLUGIN_NAME = "barman-cloud.cloudnative-pg.io"
BARMAN_PLUGIN_IMAGE_TAG = "v0.16.0@sha256:6404a416718bd7aad943c67a25a7bb20d0558b43edfeab0bf167f013ca435882"
BARMAN_PLUGIN_SIDECAR_IMAGE_TAG = "v0.16.0@sha256:c669259e20ed1e11fad821f735c396c19d929985aa05b9544b13ecc8b5a386d0"

POSTGRES_NAMESPACE = "postgres"
POSTGRES_SERVICE_ACCOUNT = "postgres"
POSTGRES_VAULT_AUTH_NAME = "postgres-auth"
POSTGRES_VAULT_ROLE = "postgres"
POSTGRES_VAULT_CONNECTION_REF = "openbao/default"

OPENBAO_ACTIVE_SERVICE_URL = "http://openbao-active.openbao.svc.cluster.local:8200"
OPENBAO_K8S_AUTH_MOUNT_PATH = "/v1/auth/kubernetes"
OPENBAO_VAULT_AUDIENCE = "vault"

CERT_MANAGER_NAMESPACE = "cert-manager"
CERT_MANAGER_CONTROLLER_SA = "cert-manager"
CERT_MANAGER_PKI_SA = "cert-manager-pg-client"
CERT_MANAGER_TOKEN_ROLE_NAME = "cert-manager-pki-token-request"
POSTGRES_PKI_VAULT_ROLE = "cert-manager-pg-postgres"

POSTGRES_SERVER_ISSUER_NAME = "openbao-postgres-server"
POSTGRES_SERVER_PKI_PATH = "pki_int/sign/postgres-server"
POSTGRES_REPLICATION_ISSUER_NAME = "openbao-postgres-replication"
POSTGRES_REPLICATION_PKI_PATH = "pki_pg_client/sign/postgres-replication"

POSTGRES_CLUSTER_NAME = "marin-postgres"
OBJECT_STORE_NAME = "cw-s3-postgres-backups"
SCHEDULED_BACKUP_NAME = "marin-postgres-daily"
BARMAN_S3_SECRET_NAME = "postgres-barman-s3"

SERVER_TLS_SECRET_NAME = "marin-postgres-server-tls"
REPLICATION_TLS_SECRET_NAME = "marin-postgres-replication-tls"

DEFAULT_STORAGE_CLASS = "shared-vast"
DEFAULT_STORAGE_SIZE = "500Gi"
DEFAULT_WAL_STORAGE_SIZE = "50Gi"
DEFAULT_INSTANCES = 3
DEFAULT_POSTGRES_IMAGE = "ghcr.io/marin-community/postgres-pgvector:16"
DEFAULT_BACKUP_BUCKET = "marin-postgres-backups"
DEFAULT_BACKUP_DESTINATION_PATH = f"s3://{DEFAULT_BACKUP_BUCKET}/"
SHARED_COREWEAVE_DATA_BUCKETS: frozenset[str] = frozenset(
    {
        "marin-us-east-02a",
        "marin-us-east-08a",
        "marin-rno2a",
        "marin-us-west-04a",
    }
)
DEFAULT_BACKUP_ENDPOINT_URL = "https://cwobject.com"
DEFAULT_BACKUP_RETENTION_POLICY = "30d"
# CloudNativePG ScheduledBackup uses a 6-field cron expression (sec min hour dom mon dow).
DEFAULT_BACKUP_SCHEDULE = "0 0 3 * * *"

CONTROL_PLANE_LABEL_KEY = "marin.oa.dev/control-plane"
CONTROL_PLANE_LABEL_VALUE = "true"
PLANE_LABEL_KEY = "marin.oa.dev/plane"
PLANE_LABEL_VALUE = "control-plane"
K8S_NAMESPACE_NAME_LABEL = "kubernetes.io/metadata.name"
HOSTNAME_TOPOLOGY_KEY = "kubernetes.io/hostname"
RACK_TOPOLOGY_KEY = "ds.coreweave.com/physical-topology.rack-name"
CNPG_RELOAD_LABEL_KEY = "cnpg.io/reload"


def control_plane_node_selector() -> dict[str, str]:
    """Return a fresh nodeSelector targeting the tainted control-plane NodePool."""
    return {CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE}


def control_plane_tolerations() -> list[dict[str, str]]:
    """Return a fresh toleration list for the control-plane NoSchedule taint."""
    return [
        {
            "key": CONTROL_PLANE_LABEL_KEY,
            "operator": "Equal",
            "value": CONTROL_PLANE_LABEL_VALUE,
            "effect": "NoSchedule",
        }
    ]


@dataclass(frozen=True)
class VaultStaticSecretSpec:
    """One OpenBao KV v2 secret synced into `postgres` by VSO."""

    name: str
    path: str
    secret_type: str = "kubernetes.io/basic-auth"
    mount: str = "secret"
    refresh_after: str = "5m"


@dataclass(frozen=True)
class ManagedRoleSpec:
    """One passwordless least-privilege PostgreSQL role managed by CloudNativePG."""

    name: str
    login: bool = True
    inherit: bool = True
    in_roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatabaseSpec:
    """One declarative CloudNativePG `Database` resource."""

    name: str
    owner: str
    extensions: tuple[str, ...] = ()


BARMAN_S3_STATIC_SECRET = VaultStaticSecretSpec(BARMAN_S3_SECRET_NAME, "postgres/barman-s3", secret_type="Opaque")

POSTGRES_STATIC_SECRETS: tuple[VaultStaticSecretSpec, ...] = (BARMAN_S3_STATIC_SECRET,)

MARINA_APPLETS_GROUP = "marina_applets"
MARINA_PUBLIC_READER_GROUP = "marina_public_reader"

POSTGRES_MANAGED_ROLES: tuple[ManagedRoleSpec, ...] = (
    # `marina_applets` is an unmanaged NOLOGIN group role created by Marina's admin
    # provisioning SQL; dynamic `applet_<id>` roles are granted to `marina_applets` so
    # CNPG's managed-role reconciler preserves `marina`'s membership without stripping
    # per-applet roles.
    ManagedRoleSpec(name="marina", in_roles=(MARINA_APPLETS_GROUP,)),
    # NOLOGIN group role holding only public-applet registry/schema read grants;
    # declared before `marina_public_ro` so CNPG creates it before applying `inRoles`.
    ManagedRoleSpec(name=MARINA_PUBLIC_READER_GROUP, login=False, inherit=True),
    ManagedRoleSpec(name="marina_public_ro", in_roles=(MARINA_PUBLIC_READER_GROUP,)),
    ManagedRoleSpec(name="grafana"),
    ManagedRoleSpec(name="codehealth"),
    ManagedRoleSpec(name="marina_human_ro"),
)

POSTGRES_DATABASES: tuple[DatabaseSpec, ...] = (
    DatabaseSpec(name="marina", owner="marina", extensions=("vector",)),
    DatabaseSpec(name="context", owner="codehealth"),
    DatabaseSpec(name="grafana", owner="grafana"),
)

# Explicit `(database, role)` mTLS client-cert bindings enforced by `pg_hba`.
# Every other `(database, role)` combination falls through to `hostssl all all ... reject`.
POSTGRES_HBA_CERT_BINDINGS: tuple[tuple[str, str], ...] = (
    ("marina", "marina"),
    ("marina", "marina_public_ro"),
    ("marina", "marina_human_ro"),
    ("grafana", "grafana"),
    ("context", "codehealth"),
    ("context", "marina_human_ro"),
)


@dataclass(frozen=True)
class PostgresStackArgs:
    """Configuration for deploying CloudNativePG PostgreSQL and Barman S3 backups."""

    storage_class: str = DEFAULT_STORAGE_CLASS
    instances: int = DEFAULT_INSTANCES
    storage_size: str = DEFAULT_STORAGE_SIZE
    wal_storage_size: str = DEFAULT_WAL_STORAGE_SIZE
    postgres_image: str = DEFAULT_POSTGRES_IMAGE
    backup_destination_path: str = DEFAULT_BACKUP_DESTINATION_PATH
    backup_endpoint_url: str = DEFAULT_BACKUP_ENDPOINT_URL
    backup_retention_policy: str = DEFAULT_BACKUP_RETENTION_POLICY
    backup_schedule: str = DEFAULT_BACKUP_SCHEDULE
    namespace: str = POSTGRES_NAMESPACE
    cluster_name: str = POSTGRES_CLUSTER_NAME
    operator_dependencies: tuple[pulumi.Resource, ...] = ()

    def __post_init__(self) -> None:
        if self.instances < 3:
            raise ValueError(f"Quorum-replicated Postgres requires at least 3 instances, got {self.instances}")
        if not self.storage_class or "local" in self.storage_class.lower():
            raise ValueError(
                "CoreWeave CKS wipes node-local storage on reboot; use a durable storageClass, "
                f"got {self.storage_class!r}"
            )
        if not self.backup_endpoint_url.startswith("https://"):
            raise ValueError(f"backup_endpoint_url must use https://, got {self.backup_endpoint_url!r}")
        if not self.backup_destination_path.startswith("s3://"):
            raise ValueError(f"backup_destination_path must use s3://, got {self.backup_destination_path!r}")
        backup_bucket = self.backup_destination_path.removeprefix("s3://").split("/", 1)[0]
        if not backup_bucket:
            raise ValueError(f"backup_destination_path must include a bucket name, got {self.backup_destination_path!r}")
        if backup_bucket in SHARED_COREWEAVE_DATA_BUCKETS:
            raise ValueError(
                f"Postgres backups must not target shared data bucket {backup_bucket!r} "
                f"(grants org-wide workload OIDC access); use dedicated bucket {DEFAULT_BACKUP_BUCKET!r}"
            )
        if len(self.backup_schedule.split()) != 6:
            raise ValueError(
                f"CNPG ScheduledBackup requires a 6-field cron expression (sec min hour dom mon dow), "
                f"got {self.backup_schedule!r}"
            )

    @classmethod
    def from_config_mapping(
        cls,
        config: Mapping[str, Any],
        *,
        prefix: str = "marin-postgres:",
        operator_dependencies: tuple[pulumi.Resource, ...] = (),
    ) -> "PostgresStackArgs":
        """Build validated stack arguments from a Pulumi YAML `config` mapping."""

        def _get(key: str, default: str) -> str:
            raw = config.get(f"{prefix}{key}")
            return default if raw is None or raw == "" else str(raw)

        raw_instances = config.get(f"{prefix}instances")
        instances = DEFAULT_INSTANCES if raw_instances is None else int(raw_instances)
        return cls(
            storage_class=_get("storageClass", DEFAULT_STORAGE_CLASS),
            instances=instances,
            storage_size=_get("storageSize", DEFAULT_STORAGE_SIZE),
            wal_storage_size=_get("walStorageSize", DEFAULT_WAL_STORAGE_SIZE),
            postgres_image=_get("postgresImage", DEFAULT_POSTGRES_IMAGE),
            backup_destination_path=_get("backupDestinationPath", DEFAULT_BACKUP_DESTINATION_PATH),
            backup_endpoint_url=_get("backupEndpointUrl", DEFAULT_BACKUP_ENDPOINT_URL),
            backup_retention_policy=_get("backupRetentionPolicy", DEFAULT_BACKUP_RETENTION_POLICY),
            backup_schedule=_get("backupSchedule", DEFAULT_BACKUP_SCHEDULE),
            operator_dependencies=operator_dependencies,
        )


def make_scope_cnpg_operator(
    namespace: str = POSTGRES_NAMESPACE,
) -> Callable[[dict[str, Any], pulumi.ResourceOptions], None]:
    """Scope CNPG admission webhooks to `namespace` and restrict admissionregistration ClusterRole resourceNames."""

    def _scope_operator(resource: dict[str, Any], _options: pulumi.ResourceOptions) -> None:
        if resource.get("kind") in {"MutatingWebhookConfiguration", "ValidatingWebhookConfiguration"}:
            for webhook in resource.get("webhooks", []):
                webhook["namespaceSelector"] = {"matchLabels": {K8S_NAMESPACE_NAME_LABEL: namespace}}
        if resource.get("kind") == "ClusterRole":
            for rule in resource.get("rules", []):
                if "admissionregistration.k8s.io" in rule.get("apiGroups", []):
                    rule["resourceNames"] = [
                        "cnpg-mutating-webhook-configuration",
                        "cnpg-validating-webhook-configuration",
                    ]

    return _scope_operator


def build_cnpg_operator_helm_values() -> dict[str, Any]:
    """Build Helm values for the namespace-scoped CloudNativePG operator on control-plane nodes."""
    return {
        "config": {"clusterWide": False},
        "image": {"tag": CNPG_OPERATOR_IMAGE_TAG},
        "nodeSelector": control_plane_node_selector(),
        "tolerations": control_plane_tolerations(),
        "resources": {
            "requests": {"cpu": "100m", "memory": "128Mi"},
            "limits": {"cpu": "1", "memory": "512Mi"},
        },
    }


def build_barman_plugin_helm_values(*, namespace: str = POSTGRES_NAMESPACE) -> dict[str, Any]:
    """Build Helm values for namespace-scoped, digest-pinned `plugin-barman-cloud` on control-plane nodes."""
    return {
        "image": {"tag": BARMAN_PLUGIN_IMAGE_TAG},
        "sidecarImage": {"tag": BARMAN_PLUGIN_SIDECAR_IMAGE_TAG},
        "rbac": {"create": False},
        "additionalEnv": [{"name": "WATCH_NAMESPACE", "value": namespace}],
        "nodeSelector": control_plane_node_selector(),
        "tolerations": control_plane_tolerations(),
        "resources": {
            "requests": {"cpu": "100m", "memory": "128Mi"},
            "limits": {"cpu": "500m", "memory": "512Mi"},
        },
    }


def build_barman_plugin_role_manifest(*, namespace: str = POSTGRES_NAMESPACE) -> dict[str, Any]:
    """Build the namespace-scoped `Role` replacing chart 0.9.0's cluster-wide `ClusterRole`.

    Mirrors the namespace-scoped rules required by `plugin-barman-cloud` v0.16.0
    (`templates/rbac.yaml`, `internal/cnpgi/operator/reconciler.go`, and
    `internal/controller/objectstore_controller.go`), while narrowing Secret access
    strictly to read-only access on `postgres-barman-s3` (preventing access to
    Postgres TLS private keys in `postgres` and eliminating all cross-namespace
    permissions). Kubernetes RBAC escalation prevention ensures the plugin's
    `roles`/`rolebindings` permissions (required to reconcile per-Cluster sidecar
    RBAC) cannot grant any permission beyond what this Role holds.
    """
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {
            "name": BARMAN_PLUGIN_ROLE_NAME,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "rules": [
            {
                "apiGroups": [""],
                "resources": ["secrets"],
                "resourceNames": [BARMAN_S3_SECRET_NAME],
                "verbs": ["get", "list", "watch"],
            },
            {
                "apiGroups": ["barmancloud.cnpg.io"],
                "resources": ["objectstores"],
                "verbs": ["create", "delete", "get", "list", "patch", "update", "watch"],
            },
            {
                "apiGroups": ["barmancloud.cnpg.io"],
                "resources": ["objectstores/finalizers"],
                "verbs": ["update"],
            },
            {
                "apiGroups": ["barmancloud.cnpg.io"],
                "resources": ["objectstores/status"],
                "verbs": ["get", "patch", "update"],
            },
            {
                "apiGroups": ["postgresql.cnpg.io"],
                "resources": ["backups"],
                "verbs": ["get", "list", "watch"],
            },
            {
                "apiGroups": ["postgresql.cnpg.io"],
                "resources": ["clusters/finalizers"],
                "verbs": ["update"],
            },
            {
                "apiGroups": ["rbac.authorization.k8s.io"],
                "resources": ["rolebindings", "roles"],
                "verbs": ["create", "get", "list", "patch", "update", "watch"],
            },
        ],
    }


def build_barman_plugin_rolebinding_manifest(*, namespace: str = POSTGRES_NAMESPACE) -> dict[str, Any]:
    """Build the namespace-scoped `RoleBinding` for the `plugin-barman-cloud` ServiceAccount."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "RoleBinding",
        "metadata": {
            "name": BARMAN_PLUGIN_ROLEBINDING_NAME,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": BARMAN_PLUGIN_ROLE_NAME,
        },
        "subjects": [
            {
                "kind": "ServiceAccount",
                "name": BARMAN_PLUGIN_SERVICE_ACCOUNT,
                "namespace": namespace,
            }
        ],
    }


def install_cnpg_operator(
    name: str = "cloudnative-pg",
    *,
    namespace: str = POSTGRES_NAMESPACE,
    k8s_provider: pulumi.ProviderResource,
    opts: pulumi.ResourceOptions | None = None,
) -> k8s.helm.v3.Chart:
    """Install the namespace-scoped CloudNativePG operator via Helm Chart with webhook scoping."""
    chart_opts = pulumi.ResourceOptions.merge(opts, pulumi.ResourceOptions(provider=k8s_provider))
    return k8s.helm.v3.Chart(
        name,
        k8s.helm.v3.ChartOpts(
            chart=CNPG_OPERATOR_CHART,
            version=CNPG_OPERATOR_CHART_VERSION,
            namespace=namespace,
            fetch_opts=k8s.helm.v3.FetchOpts(repo=CNPG_CHART_REPO),
            values=build_cnpg_operator_helm_values(),
            transformations=[make_scope_cnpg_operator(namespace)],
        ),
        opts=chart_opts,
    )


def build_pki_token_request_role_manifest(*, namespace: str = POSTGRES_NAMESPACE) -> dict[str, Any]:
    """Build a single-SA TokenRequest `Role` allowing cert-manager to mint tokens for `cert-manager-pg-client`."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {
            "name": CERT_MANAGER_TOKEN_ROLE_NAME,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "rules": [
            {
                "apiGroups": [""],
                "resources": ["serviceaccounts/token"],
                "resourceNames": [CERT_MANAGER_PKI_SA],
                "verbs": ["create"],
            }
        ],
    }


def build_pki_token_request_rolebinding_manifest(*, namespace: str = POSTGRES_NAMESPACE) -> dict[str, Any]:
    """Build the `RoleBinding` granting cert-manager's controller SA the single-SA TokenRequest Role."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "RoleBinding",
        "metadata": {
            "name": CERT_MANAGER_TOKEN_ROLE_NAME,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": CERT_MANAGER_TOKEN_ROLE_NAME,
        },
        "subjects": [
            {
                "kind": "ServiceAccount",
                "name": CERT_MANAGER_CONTROLLER_SA,
                "namespace": CERT_MANAGER_NAMESPACE,
            }
        ],
    }


def build_namespaced_openbao_issuer_manifest(
    *,
    name: str,
    pki_sign_path: str,
    namespace: str = POSTGRES_NAMESPACE,
    server: str = OPENBAO_ACTIVE_SERVICE_URL,
) -> dict[str, Any]:
    """Build a namespace-scoped OpenBao PKI `Issuer` using projected tokens from `cert-manager-pg-client`."""
    return {
        "apiVersion": "cert-manager.io/v1",
        "kind": "Issuer",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "vault": {
                "server": server,
                "path": pki_sign_path,
                "auth": {
                    "kubernetes": {
                        "mountPath": OPENBAO_K8S_AUTH_MOUNT_PATH,
                        "role": POSTGRES_PKI_VAULT_ROLE,
                        "serviceAccountRef": {
                            "name": CERT_MANAGER_PKI_SA,
                            "audiences": [OPENBAO_VAULT_AUDIENCE],
                        },
                    }
                },
            }
        },
    }


def build_server_tls_certificate_manifest(
    *,
    cluster_name: str = POSTGRES_CLUSTER_NAME,
    namespace: str = POSTGRES_NAMESPACE,
) -> dict[str, Any]:
    """Build the cert-manager `Certificate` for CNPG ServerAuth TLS (`pki_int/sign/postgres-server`)."""
    return {
        "apiVersion": "cert-manager.io/v1",
        "kind": "Certificate",
        "metadata": {
            "name": SERVER_TLS_SECRET_NAME,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "secretName": SERVER_TLS_SECRET_NAME,
            "duration": "72h",
            "renewBefore": "24h",
            "privateKey": {"algorithm": "ECDSA", "size": 256},
            "commonName": f"{cluster_name}-rw.{namespace}.svc.cluster.local",
            "dnsNames": [
                f"{cluster_name}-rw.{namespace}.svc.cluster.local",
                f"{cluster_name}-ro.{namespace}.svc.cluster.local",
                f"{cluster_name}-r.{namespace}.svc.cluster.local",
                f"{cluster_name}-rw.{namespace}.svc",
                f"{cluster_name}-ro.{namespace}.svc",
                f"{cluster_name}-r.{namespace}.svc",
            ],
            "usages": ["server auth"],
            "issuerRef": {"name": POSTGRES_SERVER_ISSUER_NAME, "kind": "Issuer"},
            "secretTemplate": {"labels": {CNPG_RELOAD_LABEL_KEY: "true"}},
        },
    }


def build_replication_tls_certificate_manifest(*, namespace: str = POSTGRES_NAMESPACE) -> dict[str, Any]:
    """Build the cert-manager `Certificate` for CNPG streaming replication mTLS."""
    return {
        "apiVersion": "cert-manager.io/v1",
        "kind": "Certificate",
        "metadata": {
            "name": REPLICATION_TLS_SECRET_NAME,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "secretName": REPLICATION_TLS_SECRET_NAME,
            "duration": "72h",
            "renewBefore": "24h",
            "privateKey": {"algorithm": "ECDSA", "size": 256},
            "commonName": "streaming_replica",
            "usages": ["client auth"],
            "issuerRef": {"name": POSTGRES_REPLICATION_ISSUER_NAME, "kind": "Issuer"},
            "secretTemplate": {"labels": {CNPG_RELOAD_LABEL_KEY: "true"}},
        },
    }


def build_postgres_vault_auth_manifest(*, namespace: str = POSTGRES_NAMESPACE) -> dict[str, Any]:
    """Build the VSO `VaultAuth` manifest binding `postgres` SA to OpenBao."""
    return {
        "apiVersion": "secrets.hashicorp.com/v1beta1",
        "kind": "VaultAuth",
        "metadata": {
            "name": POSTGRES_VAULT_AUTH_NAME,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "vaultConnectionRef": POSTGRES_VAULT_CONNECTION_REF,
            "method": "kubernetes",
            "mount": "kubernetes",
            "kubernetes": {
                "role": POSTGRES_VAULT_ROLE,
                "serviceAccount": POSTGRES_SERVICE_ACCOUNT,
                "audiences": [OPENBAO_VAULT_AUDIENCE],
            },
        },
    }


def build_postgres_vault_static_secret_manifest(
    spec: VaultStaticSecretSpec,
    *,
    namespace: str = POSTGRES_NAMESPACE,
) -> dict[str, Any]:
    """Build a VSO `VaultStaticSecret` manifest syncing one OpenBao KV v2 secret."""
    return {
        "apiVersion": "secrets.hashicorp.com/v1beta1",
        "kind": "VaultStaticSecret",
        "metadata": {
            "name": spec.name,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "vaultAuthRef": POSTGRES_VAULT_AUTH_NAME,
            "mount": spec.mount,
            "type": "kv-v2",
            "path": spec.path,
            "refreshAfter": spec.refresh_after,
            "destination": {
                "create": True,
                "name": spec.name,
                "type": spec.secret_type,
                "labels": {CNPG_RELOAD_LABEL_KEY: "true"},
            },
        },
    }


def build_object_store_manifest(
    *,
    destination_path: str = DEFAULT_BACKUP_DESTINATION_PATH,
    endpoint_url: str = DEFAULT_BACKUP_ENDPOINT_URL,
    retention_policy: str = DEFAULT_BACKUP_RETENTION_POLICY,
    namespace: str = POSTGRES_NAMESPACE,
) -> dict[str, Any]:
    """Build the `barmancloud.cnpg.io/v1` `ObjectStore` targeting CoreWeave S3."""
    return {
        "apiVersion": "barmancloud.cnpg.io/v1",
        "kind": "ObjectStore",
        "metadata": {
            "name": OBJECT_STORE_NAME,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "retentionPolicy": retention_policy,
            "configuration": {
                "destinationPath": destination_path,
                "endpointURL": endpoint_url,
                "s3AddressingStyle": "virtual",
                "s3Credentials": {
                    "accessKeyId": {
                        "name": BARMAN_S3_SECRET_NAME,
                        "key": "ACCESS_KEY_ID",
                    },
                    "secretAccessKey": {
                        "name": BARMAN_S3_SECRET_NAME,
                        "key": "SECRET_ACCESS_KEY",
                    },
                },
                "wal": {"compression": "gzip", "maxParallel": 8},
                "data": {"compression": "gzip"},
            },
        },
    }


def build_cluster_manifest(args: PostgresStackArgs) -> dict[str, Any]:
    """Build the `postgresql.cnpg.io/v1` `Cluster` manifest for `args.cluster_name`."""
    managed_roles: list[dict[str, Any]] = []
    for role in POSTGRES_MANAGED_ROLES:
        role_manifest: dict[str, Any] = {
            "name": role.name,
            "ensure": "present",
            "login": role.login,
            "inherit": role.inherit,
            "superuser": False,
            "createrole": False,
            "createdb": False,
        }
        if role.in_roles:
            role_manifest["inRoles"] = list(role.in_roles)
        managed_roles.append(role_manifest)

    return {
        "apiVersion": "postgresql.cnpg.io/v1",
        "kind": "Cluster",
        "metadata": {
            "name": args.cluster_name,
            "namespace": args.namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "instances": args.instances,
            "imageName": args.postgres_image,
            "enableSuperuserAccess": False,
            "certificates": {
                "serverTLSSecret": SERVER_TLS_SECRET_NAME,
                "serverCASecret": SERVER_TLS_SECRET_NAME,
                "clientCASecret": REPLICATION_TLS_SECRET_NAME,
                "replicationTLSSecret": REPLICATION_TLS_SECRET_NAME,
            },
            "storage": {
                "storageClass": args.storage_class,
                "size": args.storage_size,
            },
            "walStorage": {
                "storageClass": args.storage_class,
                "size": args.wal_storage_size,
            },
            "resources": {
                "requests": {"cpu": "2", "memory": "8Gi"},
                "limits": {"cpu": "8", "memory": "16Gi"},
            },
            "affinity": {
                "nodeSelector": control_plane_node_selector(),
                "tolerations": control_plane_tolerations(),
                "enablePodAntiAffinity": True,
                "podAntiAffinityType": "required",
                "topologyKey": HOSTNAME_TOPOLOGY_KEY,
                "additionalPodAntiAffinity": {
                    "preferredDuringSchedulingIgnoredDuringExecution": [
                        {
                            "weight": 100,
                            "podAffinityTerm": {
                                "labelSelector": {
                                    "matchLabels": {
                                        "cnpg.io/cluster": args.cluster_name,
                                        "cnpg.io/podRole": "instance",
                                    }
                                },
                                "topologyKey": RACK_TOPOLOGY_KEY,
                            },
                        }
                    ]
                },
            },
            "primaryUpdateStrategy": "supervised",
            "failoverDelay": 5,
            "postgresql": {
                "synchronous": {
                    "method": "any",
                    "number": 1,
                    "dataDurability": "required",
                    "failoverQuorum": True,
                },
                "parameters": {
                    "archive_timeout": "60s",
                    "max_connections": "300",
                    "shared_buffers": "4GB",
                },
                "pg_hba": [
                    "hostnossl all all 0.0.0.0/0 reject",
                    "hostnossl all all ::/0 reject",
                    *(
                        rule
                        for database, role in POSTGRES_HBA_CERT_BINDINGS
                        for rule in (
                            f"hostssl {database} {role} 0.0.0.0/0 cert",
                            f"hostssl {database} {role} ::/0 cert",
                        )
                    ),
                    "hostssl all all 0.0.0.0/0 reject",
                    "hostssl all all ::/0 reject",
                ],
            },
            "managed": {
                "roles": managed_roles,
            },
            "plugins": [
                {
                    "name": BARMAN_PLUGIN_NAME,
                    "isWALArchiver": True,
                    "parameters": {
                        "barmanObjectName": OBJECT_STORE_NAME,
                    },
                }
            ],
        },
    }


def build_database_manifest(
    spec: DatabaseSpec,
    *,
    cluster_name: str = POSTGRES_CLUSTER_NAME,
    namespace: str = POSTGRES_NAMESPACE,
) -> dict[str, Any]:
    """Build a declarative `postgresql.cnpg.io/v1` `Database` manifest."""
    db_spec: dict[str, Any] = {
        "name": spec.name,
        "owner": spec.owner,
        "ensure": "present",
        "databaseReclaimPolicy": "retain",
        "cluster": {"name": cluster_name},
    }
    if spec.extensions:
        db_spec["extensions"] = [{"name": ext, "ensure": "present"} for ext in spec.extensions]
    return {
        "apiVersion": "postgresql.cnpg.io/v1",
        "kind": "Database",
        "metadata": {
            "name": spec.name,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": db_spec,
    }


def build_scheduled_backup_manifest(
    *,
    schedule: str = DEFAULT_BACKUP_SCHEDULE,
    cluster_name: str = POSTGRES_CLUSTER_NAME,
    namespace: str = POSTGRES_NAMESPACE,
) -> dict[str, Any]:
    """Build a `ScheduledBackup` manifest using the Barman plugin with `prefer-standby` targeting."""
    return {
        "apiVersion": "postgresql.cnpg.io/v1",
        "kind": "ScheduledBackup",
        "metadata": {
            "name": SCHEDULED_BACKUP_NAME,
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "schedule": schedule,
            "backupOwnerReference": "self",
            "cluster": {"name": cluster_name},
            "method": "plugin",
            "pluginConfiguration": {
                "name": BARMAN_PLUGIN_NAME,
            },
            "target": "prefer-standby",
        },
    }


class PostgresClusterStack(pulumi.ComponentResource):
    """Barman plugin, namespace-scoped PKI Issuers/certs, VSO secrets, ObjectStore, Cluster, Databases, and Backups."""

    def __init__(
        self,
        name: str,
        args: PostgresStackArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:postgres:PostgresClusterStack", name, None, opts)

        operator_deps = list(args.operator_dependencies)

        def child_opts(
            *,
            depends_on: list[pulumi.Resource] | None = None,
            protect: bool | None = None,
            retain_on_delete: bool | None = None,
        ) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(
                parent=self,
                provider=k8s_provider,
                depends_on=depends_on,
                protect=protect,
                retain_on_delete=retain_on_delete,
            )

        barman_role_manifest = build_barman_plugin_role_manifest(namespace=args.namespace)
        self.barman_plugin_role = k8s.rbac.v1.Role(
            "barman-plugin-role",
            metadata=barman_role_manifest["metadata"],
            rules=barman_role_manifest["rules"],
            opts=child_opts(),
        )

        barman_rb_manifest = build_barman_plugin_rolebinding_manifest(namespace=args.namespace)
        self.barman_plugin_rolebinding = k8s.rbac.v1.RoleBinding(
            "barman-plugin-rb",
            metadata=barman_rb_manifest["metadata"],
            role_ref=barman_rb_manifest["roleRef"],
            subjects=barman_rb_manifest["subjects"],
            opts=child_opts(depends_on=[self.barman_plugin_role]),
        )

        self.barman_plugin_release = k8s.helm.v3.Release(
            "plugin-barman-cloud",
            name=BARMAN_PLUGIN_RELEASE_NAME,
            chart=BARMAN_PLUGIN_CHART,
            version=BARMAN_PLUGIN_CHART_VERSION,
            namespace=args.namespace,
            create_namespace=False,
            repository_opts=k8s.helm.v3.RepositoryOptsArgs(repo=CNPG_CHART_REPO),
            values=build_barman_plugin_helm_values(namespace=args.namespace),
            opts=child_opts(depends_on=[self.barman_plugin_rolebinding, *operator_deps]),
        )

        self.pki_service_account = k8s.core.v1.ServiceAccount(
            "cert-manager-pg-client-sa",
            metadata={
                "name": CERT_MANAGER_PKI_SA,
                "namespace": args.namespace,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            automount_service_account_token=False,
            opts=child_opts(),
        )

        token_role_manifest = build_pki_token_request_role_manifest(namespace=args.namespace)
        self.pki_token_request_role = k8s.rbac.v1.Role(
            "cert-manager-pki-token-request-role",
            metadata=token_role_manifest["metadata"],
            rules=token_role_manifest["rules"],
            opts=child_opts(depends_on=[self.pki_service_account]),
        )

        token_rb_manifest = build_pki_token_request_rolebinding_manifest(namespace=args.namespace)
        self.pki_token_request_rolebinding = k8s.rbac.v1.RoleBinding(
            "cert-manager-pki-token-request-rb",
            metadata=token_rb_manifest["metadata"],
            role_ref=token_rb_manifest["roleRef"],
            subjects=token_rb_manifest["subjects"],
            opts=child_opts(depends_on=[self.pki_token_request_role]),
        )

        server_issuer_manifest = build_namespaced_openbao_issuer_manifest(
            name=POSTGRES_SERVER_ISSUER_NAME,
            pki_sign_path=POSTGRES_SERVER_PKI_PATH,
            namespace=args.namespace,
        )
        self.server_tls_issuer = k8s.apiextensions.CustomResource(
            "openbao-postgres-server-issuer",
            api_version=server_issuer_manifest["apiVersion"],
            kind=server_issuer_manifest["kind"],
            metadata=server_issuer_manifest["metadata"],
            spec=server_issuer_manifest["spec"],
            opts=child_opts(depends_on=[self.pki_token_request_rolebinding]),
        )

        replication_issuer_manifest = build_namespaced_openbao_issuer_manifest(
            name=POSTGRES_REPLICATION_ISSUER_NAME,
            pki_sign_path=POSTGRES_REPLICATION_PKI_PATH,
            namespace=args.namespace,
        )
        self.replication_tls_issuer = k8s.apiextensions.CustomResource(
            "openbao-postgres-replication-issuer",
            api_version=replication_issuer_manifest["apiVersion"],
            kind=replication_issuer_manifest["kind"],
            metadata=replication_issuer_manifest["metadata"],
            spec=replication_issuer_manifest["spec"],
            opts=child_opts(depends_on=[self.pki_token_request_rolebinding]),
        )

        server_cert_manifest = build_server_tls_certificate_manifest(
            cluster_name=args.cluster_name,
            namespace=args.namespace,
        )
        self.server_tls_certificate = k8s.apiextensions.CustomResource(
            "postgres-server-tls-cert",
            api_version=server_cert_manifest["apiVersion"],
            kind=server_cert_manifest["kind"],
            metadata=server_cert_manifest["metadata"],
            spec=server_cert_manifest["spec"],
            opts=child_opts(depends_on=[self.server_tls_issuer]),
        )

        replication_cert_manifest = build_replication_tls_certificate_manifest(namespace=args.namespace)
        self.replication_tls_certificate = k8s.apiextensions.CustomResource(
            "postgres-replication-tls-cert",
            api_version=replication_cert_manifest["apiVersion"],
            kind=replication_cert_manifest["kind"],
            metadata=replication_cert_manifest["metadata"],
            spec=replication_cert_manifest["spec"],
            opts=child_opts(depends_on=[self.replication_tls_issuer]),
        )

        self.service_account = k8s.core.v1.ServiceAccount(
            "postgres-sa",
            metadata={
                "name": POSTGRES_SERVICE_ACCOUNT,
                "namespace": args.namespace,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            opts=child_opts(),
        )

        vault_auth_manifest = build_postgres_vault_auth_manifest(namespace=args.namespace)
        self.vault_auth = k8s.apiextensions.CustomResource(
            "postgres-vault-auth",
            api_version=vault_auth_manifest["apiVersion"],
            kind=vault_auth_manifest["kind"],
            metadata=vault_auth_manifest["metadata"],
            spec=vault_auth_manifest["spec"],
            opts=child_opts(depends_on=[self.service_account]),
        )

        self.vault_static_secrets: dict[str, k8s.apiextensions.CustomResource] = {}
        for secret_spec in POSTGRES_STATIC_SECRETS:
            secret_manifest = build_postgres_vault_static_secret_manifest(secret_spec, namespace=args.namespace)
            self.vault_static_secrets[secret_spec.name] = k8s.apiextensions.CustomResource(
                f"vss-{secret_spec.name}",
                api_version=secret_manifest["apiVersion"],
                kind=secret_manifest["kind"],
                metadata=secret_manifest["metadata"],
                spec=secret_manifest["spec"],
                opts=child_opts(depends_on=[self.vault_auth]),
            )

        object_store_manifest = build_object_store_manifest(
            destination_path=args.backup_destination_path,
            endpoint_url=args.backup_endpoint_url,
            retention_policy=args.backup_retention_policy,
            namespace=args.namespace,
        )
        self.object_store = k8s.apiextensions.CustomResource(
            "barman-object-store",
            api_version=object_store_manifest["apiVersion"],
            kind=object_store_manifest["kind"],
            metadata=object_store_manifest["metadata"],
            spec=object_store_manifest["spec"],
            opts=child_opts(
                depends_on=[
                    self.barman_plugin_release,
                    self.vault_static_secrets[BARMAN_S3_SECRET_NAME],
                ]
            ),
        )

        cluster_manifest = build_cluster_manifest(args)
        self.cluster = k8s.apiextensions.CustomResource(
            "postgres-cluster",
            api_version=cluster_manifest["apiVersion"],
            kind=cluster_manifest["kind"],
            metadata=cluster_manifest["metadata"],
            spec=cluster_manifest["spec"],
            opts=child_opts(
                depends_on=[
                    *operator_deps,
                    self.barman_plugin_release,
                    self.server_tls_certificate,
                    self.replication_tls_certificate,
                    self.object_store,
                    *self.vault_static_secrets.values(),
                ],
                protect=True,
                retain_on_delete=True,
            ),
        )

        self.databases: dict[str, k8s.apiextensions.CustomResource] = {}
        for db_spec in POSTGRES_DATABASES:
            db_manifest = build_database_manifest(
                db_spec,
                cluster_name=args.cluster_name,
                namespace=args.namespace,
            )
            self.databases[db_spec.name] = k8s.apiextensions.CustomResource(
                f"database-{db_spec.name}",
                api_version=db_manifest["apiVersion"],
                kind=db_manifest["kind"],
                metadata=db_manifest["metadata"],
                spec=db_manifest["spec"],
                opts=child_opts(
                    depends_on=[self.cluster],
                    protect=True,
                    retain_on_delete=True,
                ),
            )

        backup_manifest = build_scheduled_backup_manifest(
            schedule=args.backup_schedule,
            cluster_name=args.cluster_name,
            namespace=args.namespace,
        )
        self.scheduled_backup = k8s.apiextensions.CustomResource(
            "daily-scheduled-backup",
            api_version=backup_manifest["apiVersion"],
            kind=backup_manifest["kind"],
            metadata=backup_manifest["metadata"],
            spec=backup_manifest["spec"],
            opts=child_opts(depends_on=[self.cluster, self.object_store]),
        )

        self.register_outputs(
            {
                "namespace": args.namespace,
                "clusterName": args.cluster_name,
                "primaryService": f"{args.cluster_name}-rw.{args.namespace}.svc.cluster.local",
                "readOnlyService": f"{args.cluster_name}-ro.{args.namespace}.svc.cluster.local",
                "serverTlsSecret": SERVER_TLS_SECRET_NAME,
                "serverCaSecret": SERVER_TLS_SECRET_NAME,
                "clientCaSecret": REPLICATION_TLS_SECRET_NAME,
                "replicationTlsSecret": REPLICATION_TLS_SECRET_NAME,
                "objectStore": OBJECT_STORE_NAME,
                "databases": [db.name for db in POSTGRES_DATABASES],
            }
        )
