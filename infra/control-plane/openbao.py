# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenBao HA (Raft), Vault Secrets Operator (VSO), and Raft backup CronJob.

Deploys the control-plane secrets store onto the tainted control-plane NodePool
in namespace `openbao`, exposes `openbao.oa.dev` via Traefik + cert-manager,
configures a default VSO `VaultConnection`, and schedules Raft snapshot backups
to CoreWeave AI Object Storage (`s3://marin-us-east-02a/openbao-snapshots/`, owned by
`iac.buckets.coreweave`).

Each instance keeps its Raft data on a `local` PersistentVolume on its node's
NVMe, so one storage fault stops at most one of the three instances. The volume
binds the instance to its node, and the data stays when the pod is deleted. The
snapshots protect against the loss of all three instances.
"""

import shlex
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import pulumi
import pulumi_kubernetes as k8s
from cloudflare_access import OPENBAO_PUBLIC_HOST  # pyrefly: ignore[missing-import]
from iac.buckets.coreweave import OPENBAO_SNAPSHOT_BUCKET, OPENBAO_SNAPSHOT_PREFIX
from rigging.cw_oidc import (
    CW_OIDC_EXCHANGE_PATH,
    DEFAULT_CW_OBJECT_ENDPOINT,
    DEFAULT_CW_ORG_ID,
    DEFAULT_CW_TTL_SECONDS,
)
from substrate import (  # pyrefly: ignore[missing-import]
    CERT_MANAGER_NAMESPACE,
    CONTROL_PLANE_NODE_SELECTOR,
    CONTROL_PLANE_TOLERATIONS,
    OPENBAO_API_PORT,
    OPENBAO_NAMESPACE,
    OPENBAO_RAFT_PORT,
    PLANE_LABEL_KEY,
    PLANE_LABEL_VALUE,
)

# Pinned chart and container image versions for reproducible rollouts.
OPENBAO_CHART_REPO = "https://openbao.github.io/openbao-helm"
OPENBAO_CHART_NAME = "openbao"
OPENBAO_CHART_VERSION = "0.30.8"
OPENBAO_RELEASE_NAME = "openbao"

VSO_CHART_REPO = "https://helm.releases.hashicorp.com"
VSO_CHART_NAME = "vault-secrets-operator"
VSO_CHART_VERSION = "1.6.2"
VSO_RELEASE_NAME = "vault-secrets-operator"

# The server and the snapshot CronJob use the same image, so `bao operator raft
# snapshot save` always matches the server version.
OPENBAO_VERSION = "2.7.3"
OPENBAO_IMAGE_REGISTRY = "quay.io"
OPENBAO_IMAGE_REPOSITORY = "openbao/openbao"
OPENBAO_IMAGE = f"{OPENBAO_IMAGE_REGISTRY}/{OPENBAO_IMAGE_REPOSITORY}:{OPENBAO_VERSION}"
AWS_CLI_IMAGE = "amazon/aws-cli:2.27.3"

OPENBAO_RAFT_DATA_PATH = "/openbao/data"
# Static `local` PersistentVolumes, one for each control-plane node. The
# `data-openbao-<N>` PVC binds to the volume on the node where its pod is first
# scheduled, and after that the pod always runs on that node.
OPENBAO_RAFT_STORAGE_CLASS = "openbao-raft-local"
OPENBAO_RAFT_VOLUME_SIZE = "20Gi"
# The NVMe RAID of a CoreWeave node (`lib/iris/docs/coreweave.md`).
NODE_LOCAL_ROOT = "/mnt/local"
OPENBAO_RAFT_HOST_DIR_NAME = "openbao-raft"
OPENBAO_RAFT_HOST_DIR = f"{NODE_LOCAL_ROOT}/{OPENBAO_RAFT_HOST_DIR_NAME}"
OPENBAO_RAFT_PREPARE_DEADLINE = 300

OPENBAO_ACTIVE_SERVICE_URL = f"http://openbao-active.{OPENBAO_NAMESPACE}.svc.cluster.local:{OPENBAO_API_PORT}"
# Distinct cert/secret name so rollout issues cleanly alongside legacy `Ingress/openbao`
# (whose cert-manager ingress-shim owns `Certificate/openbao-tls`).
OPENBAO_API_TLS_SECRET_NAME = "openbao-api-tls"
OPENBAO_API_TLS_CERTIFICATE_NAME = "openbao-api-tls"
OPENBAO_API_INGRESS_ROUTE_NAME = "openbao-api"
OPENBAO_CW_SPOKES_MIDDLEWARE_NAME = "openbao-cw-spokes-ipallowlist"
OPENBAO_BACKUP_CRONJOB_NAME = "openbao-raft-snapshot"
OPENBAO_BACKUP_SERVICE_ACCOUNT = "openbao-backup"
OPENBAO_BACKUP_ROLE = "snapshot-backup"
# OpenBao identity OIDC role whose JWT CoreWeave exchanges for temporary S3 credentials
# (`infra/openbao-config`, readable by policy `snapshot-backup`).
OPENBAO_BACKUP_OIDC_ROLE = "cw-openbao-backup"
OPENBAO_BACKUP_LOGIN_TOKEN_DIR = "/var/run/secrets/openbao-login"
OPENBAO_BACKUP_SNAPSHOT_DIR = "/snapshots"
# In-memory volume that passes the CoreWeave exchange request from the snapshot
# container to the upload container. The upload container writes its AWS CLI
# config and temporary credentials here too.
OPENBAO_BACKUP_EXCHANGE_DIR = "/exchange"
OPENBAO_BACKUP_EXCHANGE_REQUEST = f"{OPENBAO_BACKUP_EXCHANGE_DIR}/request.json"
OPENBAO_BACKUP_CREDENTIALS_FILE = f"{OPENBAO_BACKUP_EXCHANGE_DIR}/credentials.json"
OPENBAO_BACKUP_AWS_CONFIG_FILE = f"{OPENBAO_BACKUP_EXCHANGE_DIR}/aws-config"
OPENBAO_BACKUP_SCHEDULE = "*/15 * * * *"
# Shorter than the schedule interval, so a hung job cannot block the next one
# under `concurrencyPolicy: Forbid`.
OPENBAO_BACKUP_DEADLINE = 600
OPENBAO_REPLICAS = 3
# The OpenBao image user (uid 100, gid 1000), the same as the server pods.
OPENBAO_UID = 100
OPENBAO_GID = 1000

COREWEAVE_S3_ENDPOINT = "https://cwobject.com"
COREWEAVE_OIDC_EXCHANGE_URL = f"{DEFAULT_CW_OBJECT_ENDPOINT}{CW_OIDC_EXCHANGE_PATH}"
OPENBAO_SNAPSHOT_S3_URI = f"s3://{OPENBAO_SNAPSHOT_BUCKET}/{OPENBAO_SNAPSHOT_PREFIX}/"
# The AWS CLI reads the temporary credentials through `credential_process`, which needs
# `"Version": 1`, `AccessKeyId`, and `SecretAccessKey`. These `sed` expressions rename
# the keys of CoreWeave's flat exchange response, and the CLI validates the result.
CW_CREDENTIALS_SED_EXPRESSIONS: tuple[str, ...] = (
    '1s/^[[:space:]]*{/{"Version": 1, /',
    's/"accessKeyId"/"AccessKeyId"/',
    's/"secretKey"/"SecretAccessKey"/',
    's/"sessionToken"/"SessionToken"/',
)

# CoreWeave remote-spoke public egress CIDRs (`cw-rno2a`, `cw-us-east-08a`).
# Intentionally excludes `10.0.0.0/8` (hub workloads use cluster-internal
# `openbao-active:8200`, avoiding a fail-open SNAT trap if Traefik's
# `externalTrafficPolicy` ever changed) and never sets `ipStrategy`
# so Traefik checks TCP RemoteAddr directly rather than spoofable XFF headers.
COREWEAVE_SPOKE_IP_RANGES: tuple[str, ...] = (
    "192.112.160.0/20",
    "166.19.0.0/16",
)

# Hub's co-located spoke secrets are fetched cluster-internally; never expose
# them on `openbao.oa.dev`.
HUB_COLOCATED_SPOKE_KV_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "/v1/secret/data/iris/spokes/cw-us-east-02a/",
    "/v1/secret/data/finelog/spokes/cw-us-east-02a/",
)

# Strict HTTPS-only, method-pinned machine/CLI API routes on `openbao.oa.dev`.
# Split into CoreWeave-spoke-only routes (gated by `openbao-cw-spokes-ipallowlist`,
# including spoke K8s logins and spoke KV/OIDC reads) and global routes
# (CoreWeave WIF discovery, human CLI OIDC + S3, short-lived EdDSA Iris task JWT
# login under `auth/iris-jwt-<cluster>/login` so hub-cluster pods on `cw-us-east-02a`
# hairpinning via TLS do not hit the spoke IP allowlist, per-user task KV CRUD under
# `secret/{data,metadata}/tasks/users/*`, read-only team task KV under
# `secret/data/tasks/teams/*`, and `bao kv` mount discovery under
# `/v1/sys/internal/ui/mounts/secret/tasks/{users,teams}/*`).
# Blocks `/ui/*`, `/v1/sys/*` (outside spoke-only `GET /v1/sys/seal-status` and
# task-KV mount discovery), `/v1/pki*`, `/v1/auth/kubernetes/*`, auth/identity
# `/config` & `/role/*` & `/key/*`, hub-only OIDC roles (`cw-iris-hub`,
# `cw-finelog-hub`, `cw-openbao-backup`), and hub/admin KV paths at Traefik before
# reaching OpenBao. Operators access the UI and admin APIs over
# `kubectl -n openbao port-forward svc/openbao-active 8200:8200`.
OPENBAO_SPOKE_GET_EXACT_PATHS: tuple[str, ...] = (
    "/v1/sys/seal-status",
    "/v1/secret/data/shared/principal-directory",
    "/v1/identity/oidc/token/cw-iris-spoke",
    "/v1/identity/oidc/token/cw-finelog-spoke",
    "/v1/identity/oidc/token/cw-task-user",
)
OPENBAO_SPOKE_GET_PATH_PREFIXES: tuple[str, ...] = (
    "/v1/secret/data/iris/spokes/",
    "/v1/secret/data/finelog/spokes/",
)
OPENBAO_SPOKE_WRITE_PATH_REGEXPS: tuple[str, ...] = (r"^/v1/auth/k8s-[a-z0-9-]+/login$",)

OPENBAO_PUBLIC_GET_EXACT_PATHS: tuple[str, ...] = (
    "/v1/identity/oidc/.well-known/openid-configuration",
    "/v1/identity/oidc/.well-known/keys",
    "/v1/auth/oidc/oidc/callback",
    "/v1/auth/token/lookup-self",
    "/v1/identity/oidc/token/cw-human",
)
OPENBAO_PUBLIC_GET_PATH_PREFIXES: tuple[str, ...] = (
    "/v1/secret/data/tasks/users/",
    "/v1/secret/metadata/tasks/users/",
    "/v1/secret/data/tasks/teams/",
    "/v1/sys/internal/ui/mounts/secret/tasks/users/",
    "/v1/sys/internal/ui/mounts/secret/tasks/teams/",
)
OPENBAO_PUBLIC_WRITE_EXACT_PATHS: tuple[str, ...] = (
    "/v1/auth/oidc/oidc/auth_url",
    "/v1/auth/token/renew-self",
    "/v1/auth/token/revoke-self",
)
OPENBAO_PUBLIC_WRITE_PATH_PREFIXES: tuple[str, ...] = (
    "/v1/secret/data/tasks/users/",
    "/v1/secret/metadata/tasks/users/",
)
OPENBAO_PUBLIC_WRITE_PATH_REGEXPS: tuple[str, ...] = (r"^/v1/auth/iris-jwt-[a-z0-9-]+/login$",)
OPENBAO_PUBLIC_DELETE_PATH_PREFIXES: tuple[str, ...] = (
    "/v1/secret/data/tasks/users/",
    "/v1/secret/metadata/tasks/users/",
)

VSO_ALLOWED_NAMESPACES: tuple[str, ...] = (
    "openbao",
    "iris-hub",
    "finelog-hub",
    "loom",
    "grafana",
    CERT_MANAGER_NAMESPACE,
    "postgres",
    "marina",
    "iris",
)


@dataclass(frozen=True)
class OpenBaoStackArgs:
    """Arguments for deploying OpenBao HA, VSO, and Raft backup CronJob."""

    public_host: str = OPENBAO_PUBLIC_HOST
    replicas: int = OPENBAO_REPLICAS
    raft_volume_size: str = OPENBAO_RAFT_VOLUME_SIZE
    backup_schedule: str = OPENBAO_BACKUP_SCHEDULE
    namespace_dependency: pulumi.Resource | None = None
    nodepool_dependency: pulumi.Resource | None = None

    def __post_init__(self) -> None:
        if self.replicas < 3 or self.replicas % 2 == 0:
            raise ValueError(f"OpenBao HA Raft requires an odd replica count >= 3, got {self.replicas}")


def build_openbao_raft_hcl(*, replicas: int = OPENBAO_REPLICAS) -> str:
    """Render the OpenBao HA Raft HCL configuration.

    Uses 3-of-5 Shamir unseal (`bao operator init -key-shares=5 -key-threshold=3`).
    To migrate to KMS auto-unseal, uncomment the appropriate `seal` stanza
    pointing at a fresh, KMS-only cloud account and run `bao operator unseal -migrate`.
    """
    retry_join_blocks = []
    for idx in range(replicas):
        peer_url = f"http://{OPENBAO_RELEASE_NAME}-{idx}.{OPENBAO_RELEASE_NAME}-internal:{OPENBAO_API_PORT}"
        retry_join_blocks.append(f'  retry_join {{\n    leader_api_addr = "{peer_url}"\n  }}')
    retry_joins = "\n".join(retry_join_blocks)
    return f"""ui = true
disable_mlock = true
log_format = "json"

listener "tcp" {{
  tls_disable = 1
  address = "[::]:{OPENBAO_API_PORT}"
  cluster_address = "[::]:{OPENBAO_RAFT_PORT}"
}}

storage "raft" {{
  path = "{OPENBAO_RAFT_DATA_PATH}"
{retry_joins}
}}

service_registration "kubernetes" {{}}

audit "file" "stdout" {{
  options {{
    file_path = "stdout"
    format    = "json"
  }}
}}

# Default unseal: 3-of-5 Shamir keys (initialized out-of-band via `bao operator init`).
# Optional KMS auto-unseal migration (provision a fresh KMS-only account first, then
# uncomment one stanza below and run `bao operator unseal -migrate` on each node):
#
# seal "awskms" {{
#   region     = "us-east-1"
#   kms_key_id = "arn:aws:kms:us-east-1:<fresh-kms-account-id>:key/<key-id>"
# }}
#
# seal "gcpckms" {{
#   project     = "<fresh-kms-only-gcp-project>"
#   region      = "us-central1"
#   key_ring    = "openbao-unseal"
#   crypto_key  = "openbao-unseal-key"
# }}
"""


def build_openbao_helm_values(
    *,
    replicas: int = OPENBAO_REPLICAS,
    raft_volume_size: str = OPENBAO_RAFT_VOLUME_SIZE,
) -> dict[str, Any]:
    """Build Helm values for the 3-node HA Raft OpenBao deployment."""
    return {
        "global": {
            "enabled": True,
            "tlsDisable": True,
        },
        "injector": {
            "enabled": False,
        },
        "ui": {
            "enabled": True,
            "serviceType": "ClusterIP",
            "servicePort": OPENBAO_API_PORT,
        },
        "server": {
            "image": {
                "registry": OPENBAO_IMAGE_REGISTRY,
                "repository": OPENBAO_IMAGE_REPOSITORY,
                "tag": OPENBAO_VERSION,
            },
            "nodeSelector": dict(CONTROL_PLANE_NODE_SELECTOR),
            "tolerations": [dict(t) for t in CONTROL_PLANE_TOLERATIONS],
            "affinity": {
                "podAntiAffinity": {
                    "requiredDuringSchedulingIgnoredDuringExecution": [
                        {
                            "labelSelector": {
                                "matchLabels": {
                                    "app.kubernetes.io/name": OPENBAO_CHART_NAME,
                                    "app.kubernetes.io/instance": OPENBAO_RELEASE_NAME,
                                    "component": "server",
                                }
                            },
                            "topologyKey": "kubernetes.io/hostname",
                        }
                    ]
                }
            },
            # Raft data is on node-local NVMe. On the shared `shared-vast` NFS storage
            # class, one NFS fault blocked `fsync` on two instances at once and Raft
            # lost quorum (#13269).
            "dataStorage": {
                "enabled": True,
                "size": raft_volume_size,
                "storageClass": OPENBAO_RAFT_STORAGE_CLASS,
                "accessMode": "ReadWriteOnce",
                "mountPath": OPENBAO_RAFT_DATA_PATH,
            },
            # Audit events are emitted as JSON on stdout (enabled in openbao/bootstrap.sh
            # via `bao audit enable file file_path=stdout`), so no local audit PVC is needed.
            "auditStorage": {
                "enabled": False,
            },
            "standalone": {
                "enabled": False,
            },
            "ha": {
                "enabled": True,
                "replicas": replicas,
                "raft": {
                    "enabled": True,
                    "setNodeId": True,
                    "config": build_openbao_raft_hcl(replicas=replicas),
                },
            },
        },
    }


def build_openbao_certificate_manifest(
    *,
    name: str,
    host: str,
    tls_secret: str,
    cluster_issuer: str,
) -> dict[str, Any]:
    """Build a cert-manager DNS-01 Certificate for direct TLS on an OpenBao public host."""
    return {
        "apiVersion": "cert-manager.io/v1",
        "kind": "Certificate",
        "metadata": {
            "name": name,
            "namespace": OPENBAO_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "secretName": tls_secret,
            "dnsNames": [host],
            "issuerRef": {
                "name": cluster_issuer,
                "kind": "ClusterIssuer",
            },
        },
    }


def build_openbao_spokes_ipallowlist_middleware_manifest(
    *,
    source_ranges: tuple[str, ...] = COREWEAVE_SPOKE_IP_RANGES,
) -> dict[str, Any]:
    """Build the Traefik IPAllowList Middleware restricting spoke endpoints to CoreWeave CIDRs."""
    return {
        "apiVersion": "traefik.io/v1alpha1",
        "kind": "Middleware",
        "metadata": {
            "name": OPENBAO_CW_SPOKES_MIDDLEWARE_NAME,
            "namespace": OPENBAO_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "ipAllowList": {
                "sourceRange": list(source_ranges),
            }
        },
    }


def _join_path_matchers(
    *,
    exact: tuple[str, ...] = (),
    prefixes: tuple[str, ...] = (),
    regexps: tuple[str, ...] = (),
) -> str:
    clauses = [
        *(f"Path(`{path}`)" for path in exact),
        *(f"PathPrefix(`{prefix}`)" for prefix in prefixes),
        *(f"PathRegexp(`{pattern}`)" for pattern in regexps),
    ]
    return " || ".join(clauses)


def build_openbao_api_routes(*, host: str = OPENBAO_PUBLIC_HOST) -> list[dict[str, Any]]:
    """Build method-pinned Traefik IngressRoute rules split by CoreWeave-spoke vs global scope."""
    backend = [{"name": f"{OPENBAO_RELEASE_NAME}-active", "port": OPENBAO_API_PORT}]
    spoke_middlewares = [{"name": OPENBAO_CW_SPOKES_MIDDLEWARE_NAME, "namespace": OPENBAO_NAMESPACE}]

    spoke_exact = _join_path_matchers(exact=OPENBAO_SPOKE_GET_EXACT_PATHS)
    spoke_kv_prefixes = _join_path_matchers(prefixes=OPENBAO_SPOKE_GET_PATH_PREFIXES)
    hub_exclusions = " && ".join(f"!PathPrefix(`{p}`)" for p in HUB_COLOCATED_SPOKE_KV_EXCLUDED_PREFIXES)
    spoke_get_rule = f"Host(`{host}`) && Method(`GET`) && ({spoke_exact} || (({spoke_kv_prefixes}) && {hub_exclusions}))"

    spoke_write_paths = _join_path_matchers(regexps=OPENBAO_SPOKE_WRITE_PATH_REGEXPS)
    # Vault/OpenBao Go SDK Logical().Write sends PUT; CLI/urllib clients send POST.
    spoke_write_rule = f"Host(`{host}`) && (Method(`POST`) || Method(`PUT`)) && ({spoke_write_paths})"

    public_get_paths = _join_path_matchers(
        exact=OPENBAO_PUBLIC_GET_EXACT_PATHS,
        prefixes=OPENBAO_PUBLIC_GET_PATH_PREFIXES,
    )
    public_get_rule = f"Host(`{host}`) && Method(`GET`) && ({public_get_paths})"

    public_write_paths = _join_path_matchers(
        exact=OPENBAO_PUBLIC_WRITE_EXACT_PATHS,
        prefixes=OPENBAO_PUBLIC_WRITE_PATH_PREFIXES,
        regexps=OPENBAO_PUBLIC_WRITE_PATH_REGEXPS,
    )
    public_write_rule = f"Host(`{host}`) && (Method(`POST`) || Method(`PUT`)) && ({public_write_paths})"

    public_delete_paths = _join_path_matchers(prefixes=OPENBAO_PUBLIC_DELETE_PATH_PREFIXES)
    public_delete_rule = f"Host(`{host}`) && Method(`DELETE`) && ({public_delete_paths})"

    return [
        {"match": spoke_get_rule, "kind": "Rule", "middlewares": spoke_middlewares, "services": backend},
        {"match": spoke_write_rule, "kind": "Rule", "middlewares": spoke_middlewares, "services": backend},
        {"match": public_get_rule, "kind": "Rule", "services": backend},
        {"match": public_write_rule, "kind": "Rule", "services": backend},
        {"match": public_delete_rule, "kind": "Rule", "services": backend},
    ]


def build_openbao_api_ingress_route_manifest(
    *,
    ingress_class: str,
    host: str = OPENBAO_PUBLIC_HOST,
    tls_secret: str = OPENBAO_API_TLS_SECRET_NAME,
) -> dict[str, Any]:
    """Build the HTTPS-only Traefik IngressRoute exposing OpenBao's allowlisted machine/CLI API."""
    if not ingress_class:
        raise ValueError("ingress_class must be non-empty so Traefik's CRD provider selects IngressRoute/openbao-api")
    return {
        "apiVersion": "traefik.io/v1alpha1",
        "kind": "IngressRoute",
        "metadata": {
            "name": OPENBAO_API_INGRESS_ROUTE_NAME,
            "namespace": OPENBAO_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "ingressClassName": ingress_class,
            "entryPoints": ["websecure"],
            "routes": build_openbao_api_routes(host=host),
            "tls": {"secretName": tls_secret},
        },
    }


def build_vso_helm_values() -> dict[str, Any]:
    """Build Helm values for Vault Secrets Operator (VSO) on control-plane nodes."""
    return {
        "controller": {
            "nodeSelector": dict(CONTROL_PLANE_NODE_SELECTOR),
            "tolerations": [dict(t) for t in CONTROL_PLANE_TOLERATIONS],
            "manager": {
                "clientCache": {
                    "persistenceModel": "direct-unencrypted",
                }
            },
        },
        "defaultVaultConnection": {
            "enabled": False,
        },
        "defaultAuthMethod": {
            "enabled": False,
            "allowedNamespaces": list(VSO_ALLOWED_NAMESPACES),
        },
    }


def build_default_vault_connection_manifest(
    *,
    address: str = OPENBAO_ACTIVE_SERVICE_URL,
) -> dict[str, Any]:
    """Build the default VSO `VaultConnection` CRD pointing to OpenBao active."""
    return {
        "apiVersion": "secrets.hashicorp.com/v1beta1",
        "kind": "VaultConnection",
        "metadata": {
            "name": "default",
            "namespace": OPENBAO_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "address": address,
            "skipTLSVerify": False,
        },
    }


class ExistingRaftData(StrEnum):
    """What the prepare Job does when the node's Raft directory already has files."""

    REJECT = "reject"
    """Fail, so that a volume never starts with Raft data of an earlier peer."""

    ERASE = "erase"
    """Delete the files. Use only when no PersistentVolume names the node, so no pod mounts the directory."""


def build_raft_storage_class_manifest() -> dict[str, Any]:
    """Build the StorageClass of the static node-local Raft volumes."""
    return {
        "apiVersion": "storage.k8s.io/v1",
        "kind": "StorageClass",
        "metadata": {
            "name": OPENBAO_RAFT_STORAGE_CLASS,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "provisioner": "kubernetes.io/no-provisioner",
        # The scheduler selects the node first, and then binds the PVC to the volume on that node.
        "volumeBindingMode": "WaitForFirstConsumer",
        "reclaimPolicy": "Retain",
    }


def build_raft_local_volume_manifest(*, node: str, size: str = OPENBAO_RAFT_VOLUME_SIZE) -> dict[str, Any]:
    """Build the `local` PersistentVolume for the Raft data on one control-plane node."""
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolume",
        "metadata": {
            "name": f"{OPENBAO_RAFT_HOST_DIR_NAME}-{node}",
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "capacity": {"storage": size},
            "accessModes": ["ReadWriteOnce"],
            "volumeMode": "Filesystem",
            "persistentVolumeReclaimPolicy": "Retain",
            "storageClassName": OPENBAO_RAFT_STORAGE_CLASS,
            "local": {"path": OPENBAO_RAFT_HOST_DIR},
            "nodeAffinity": {
                "required": {
                    "nodeSelectorTerms": [
                        {"matchExpressions": [{"key": "kubernetes.io/hostname", "operator": "In", "values": [node]}]}
                    ]
                }
            },
        },
    }


def build_raft_prepare_job_manifest(*, node: str, existing_data: ExistingRaftData) -> dict[str, Any]:
    """Build the Job that makes the Raft directory of one node's `local` PersistentVolume.

    A `local` volume needs its directory to exist before a pod can mount it. The
    Job makes the directory, owned by the OpenBao user and empty, so a pod that
    mounts it starts as a new Raft peer. Kubernetes binds a PVC to a volume
    without regard to this Job, so apply the node's volume only after the Job
    completes.
    """
    host_root_mount = "/host-local"
    raft_dir = f"{host_root_mount}/{OPENBAO_RAFT_HOST_DIR_NAME}"
    script = f'set -eu\nmkdir -p "{raft_dir}"\n'
    if existing_data is ExistingRaftData.ERASE:
        script += f'find "{raft_dir}" -mindepth 1 -delete\n'
    script += (
        f'if [ -n "$(ls -A "{raft_dir}")" ]; then\n'
        f'  echo "{OPENBAO_RAFT_HOST_DIR} on {node} is not empty" >&2\n'
        "  exit 1\n"
        "fi\n"
        f'chmod 0700 "{raft_dir}"\n'
        f'chown {OPENBAO_UID}:{OPENBAO_GID} "{raft_dir}"\n'
    )
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": f"{OPENBAO_RAFT_HOST_DIR_NAME}-prepare-{node}",
            "namespace": OPENBAO_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": OPENBAO_RAFT_PREPARE_DEADLINE,
            "ttlSecondsAfterFinished": 3600,
            "template": {
                "metadata": {"labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE}},
                "spec": {
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": False,
                    "nodeSelector": {**CONTROL_PLANE_NODE_SELECTOR, "kubernetes.io/hostname": node},
                    "tolerations": [dict(t) for t in CONTROL_PLANE_TOLERATIONS],
                    # `type: Directory` fails the pod when the node has no NVMe mount, so the
                    # Job never writes the Raft directory to the root file system.
                    "volumes": [{"name": "node-local", "hostPath": {"path": NODE_LOCAL_ROOT, "type": "Directory"}}],
                    "containers": [
                        {
                            "name": "prepare",
                            "image": OPENBAO_IMAGE,
                            "command": ["sh", "-c", script],
                            "volumeMounts": [{"name": "node-local", "mountPath": host_root_mount}],
                            # Root with only the capabilities to make, erase, and give the directory.
                            "securityContext": {
                                "runAsUser": 0,
                                "runAsGroup": 0,
                                "runAsNonRoot": False,
                                "allowPrivilegeEscalation": False,
                                "readOnlyRootFilesystem": True,
                                "capabilities": {"drop": ["ALL"], "add": ["CHOWN", "DAC_OVERRIDE", "FOWNER"]},
                                "seccompProfile": {"type": "RuntimeDefault"},
                            },
                        }
                    ],
                },
            },
        },
    }


def build_backup_service_account_manifest() -> dict[str, Any]:
    """Build the ServiceAccount the snapshot CronJob uses to log in to OpenBao (role `snapshot-backup`)."""
    return {
        "apiVersion": "v1",
        "kind": "ServiceAccount",
        "metadata": {
            "name": OPENBAO_BACKUP_SERVICE_ACCOUNT,
            "namespace": OPENBAO_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "automountServiceAccountToken": False,
    }


def build_raft_backup_cronjob_manifest(
    *,
    schedule: str = OPENBAO_BACKUP_SCHEDULE,
    openbao_address: str = OPENBAO_ACTIVE_SERVICE_URL,
) -> dict[str, Any]:
    """Build the OpenBao Raft snapshot CronJob.

    The `take-snapshot` init container logs in to OpenBao with the
    `openbao-backup` ServiceAccount (role `snapshot-backup`), saves a Raft
    snapshot, and reads a `cw-openbao-backup` OIDC JWT. The `upload-snapshot`
    container exchanges the JWT with CoreWeave for temporary S3 credentials and
    uploads the snapshot to `OPENBAO_SNAPSHOT_S3_URI`. Only the init container
    gets the ServiceAccount token, so the upload container cannot log in to
    OpenBao, and no long-lived S3 key exists.
    """
    snapshot_script = (
        "set -euo pipefail\n"
        f'BAO_TOKEN="$(bao write -field=token auth/kubernetes/login role={OPENBAO_BACKUP_ROLE} '
        f'jwt=@{OPENBAO_BACKUP_LOGIN_TOKEN_DIR}/token)"\n'
        "export BAO_TOKEN\n"
        'STAMP="$(date -u +%Y%m%dT%H%M%SZ)"\n'
        f'bao operator raft snapshot save "{OPENBAO_BACKUP_SNAPSHOT_DIR}/openbao-raft-${{STAMP}}.snap"\n'
        f'OIDC_TOKEN="$(bao read -field=token identity/oidc/token/{OPENBAO_BACKUP_OIDC_ROLE})"\n'
        'printf \'{"orgId":"%s","oidcToken":"%s","durationSeconds":%s}\' '
        f'"$CW_ORG_ID" "$OIDC_TOKEN" "$CW_CREDENTIAL_SECONDS" > {OPENBAO_BACKUP_EXCHANGE_REQUEST}\n'
    )
    # CoreWeave S3 rejects path-style requests, so the profile sets virtual addressing.
    sed_args = " ".join(f"-e {shlex.quote(expression)}" for expression in CW_CREDENTIALS_SED_EXPRESSIONS)
    upload_script = (
        "set -euo pipefail\n"
        "curl --fail --silent --show-error --max-time 60 -H 'Content-Type: application/json' "
        f'--data-binary @{OPENBAO_BACKUP_EXCHANGE_REQUEST} "$CW_OIDC_EXCHANGE_URL" \\\n'
        f"  | sed {sed_args} > {OPENBAO_BACKUP_CREDENTIALS_FILE}\n"
        f"printf '[default]\\ncredential_process = cat {OPENBAO_BACKUP_CREDENTIALS_FILE}\\n"
        's3 =\\n  addressing_style = virtual\\n\' > "$AWS_CONFIG_FILE"\n'
        f'aws s3 cp {OPENBAO_BACKUP_SNAPSHOT_DIR}/ "$SNAPSHOT_S3_URI" --recursive --endpoint-url "$S3_ENDPOINT"\n'
    )
    container_security_context = {
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
    }
    return {
        "apiVersion": "batch/v1",
        "kind": "CronJob",
        "metadata": {
            "name": OPENBAO_BACKUP_CRONJOB_NAME,
            "namespace": OPENBAO_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "schedule": schedule,
            "concurrencyPolicy": "Forbid",
            "successfulJobsHistoryLimit": 3,
            "failedJobsHistoryLimit": 3,
            "jobTemplate": {
                "spec": {
                    "backoffLimit": 2,
                    "activeDeadlineSeconds": OPENBAO_BACKUP_DEADLINE,
                    "template": {
                        "metadata": {
                            "labels": {
                                "app.kubernetes.io/name": OPENBAO_BACKUP_CRONJOB_NAME,
                                PLANE_LABEL_KEY: PLANE_LABEL_VALUE,
                            }
                        },
                        "spec": {
                            "serviceAccountName": OPENBAO_BACKUP_SERVICE_ACCOUNT,
                            "automountServiceAccountToken": False,
                            "restartPolicy": "OnFailure",
                            "nodeSelector": dict(CONTROL_PLANE_NODE_SELECTOR),
                            "tolerations": [dict(t) for t in CONTROL_PLANE_TOLERATIONS],
                            # The image users are not numeric (`openbao`) or are root (`aws-cli`),
                            # so `runAsNonRoot` needs an explicit uid.
                            "securityContext": {
                                "runAsNonRoot": True,
                                "runAsUser": OPENBAO_UID,
                                "runAsGroup": OPENBAO_GID,
                                "fsGroup": OPENBAO_GID,
                                "seccompProfile": {"type": "RuntimeDefault"},
                            },
                            "volumes": [
                                {
                                    "name": "openbao-login",
                                    "projected": {
                                        "sources": [{"serviceAccountToken": {"path": "token", "expirationSeconds": 600}}]
                                    },
                                },
                                {"name": "snapshots", "emptyDir": {}},
                                # The OIDC JWT and the temporary S3 credentials stay in memory.
                                {"name": "exchange", "emptyDir": {"medium": "Memory", "sizeLimit": "1Mi"}},
                            ],
                            "initContainers": [
                                {
                                    "name": "take-snapshot",
                                    "image": OPENBAO_IMAGE,
                                    "command": ["sh", "-c", snapshot_script],
                                    "env": [
                                        {"name": "BAO_ADDR", "value": openbao_address},
                                        {"name": "CW_ORG_ID", "value": DEFAULT_CW_ORG_ID},
                                        {"name": "CW_CREDENTIAL_SECONDS", "value": str(DEFAULT_CW_TTL_SECONDS)},
                                    ],
                                    "volumeMounts": [
                                        {
                                            "name": "openbao-login",
                                            "mountPath": OPENBAO_BACKUP_LOGIN_TOKEN_DIR,
                                            "readOnly": True,
                                        },
                                        {"name": "snapshots", "mountPath": OPENBAO_BACKUP_SNAPSHOT_DIR},
                                        {"name": "exchange", "mountPath": OPENBAO_BACKUP_EXCHANGE_DIR},
                                    ],
                                    "securityContext": dict(container_security_context),
                                }
                            ],
                            "containers": [
                                {
                                    "name": "upload-snapshot",
                                    "image": AWS_CLI_IMAGE,
                                    "command": ["sh", "-c", upload_script],
                                    "env": [
                                        {"name": "CW_OIDC_EXCHANGE_URL", "value": COREWEAVE_OIDC_EXCHANGE_URL},
                                        {"name": "S3_ENDPOINT", "value": COREWEAVE_S3_ENDPOINT},
                                        {"name": "SNAPSHOT_S3_URI", "value": OPENBAO_SNAPSHOT_S3_URI},
                                        {"name": "AWS_CONFIG_FILE", "value": OPENBAO_BACKUP_AWS_CONFIG_FILE},
                                        # A path that does not exist, so the CLI reads no static key.
                                        {
                                            "name": "AWS_SHARED_CREDENTIALS_FILE",
                                            "value": f"{OPENBAO_BACKUP_EXCHANGE_DIR}/no-credentials",
                                        },
                                        {"name": "AWS_DEFAULT_REGION", "value": "auto"},
                                        {"name": "AWS_EC2_METADATA_DISABLED", "value": "true"},
                                    ],
                                    "volumeMounts": [
                                        {
                                            "name": "snapshots",
                                            "mountPath": OPENBAO_BACKUP_SNAPSHOT_DIR,
                                            "readOnly": True,
                                        },
                                        {"name": "exchange", "mountPath": OPENBAO_BACKUP_EXCHANGE_DIR},
                                    ],
                                    "securityContext": dict(container_security_context),
                                }
                            ],
                        },
                    },
                }
            },
        },
    }


class OpenBaoStack(pulumi.ComponentResource):
    """OpenBao 3-node HA Raft cluster, VSO, and the Raft snapshot CronJob.

    The stack declares the Raft StorageClass but not its `local` PersistentVolumes.
    Each volume names a node, so operators make one when a control-plane node
    gets Raft data (`render_openbao.py raft-prepare` and `raft-volume`,
    `docs/ops/coreweave-operations.md` section 5).
    """

    def __init__(
        self,
        name: str,
        args: OpenBaoStackArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:control-plane:OpenBaoStack", name, None, opts)

        base_deps: list[pulumi.Resource] = []
        if args.namespace_dependency is not None:
            base_deps.append(args.namespace_dependency)
        if args.nodepool_dependency is not None:
            base_deps.append(args.nodepool_dependency)

        def child_opts(*, depends_on: list[pulumi.Resource] | None = None) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(
                parent=self,
                provider=k8s_provider,
                depends_on=depends_on,
            )

        storage_class_manifest = build_raft_storage_class_manifest()
        self.raft_storage_class = k8s.storage.v1.StorageClass(
            OPENBAO_RAFT_STORAGE_CLASS,
            metadata=storage_class_manifest["metadata"],
            provisioner=storage_class_manifest["provisioner"],
            volume_binding_mode=storage_class_manifest["volumeBindingMode"],
            reclaim_policy=storage_class_manifest["reclaimPolicy"],
            opts=child_opts(),
        )

        self.openbao_release = k8s.helm.v3.Release(
            "openbao",
            name=OPENBAO_RELEASE_NAME,
            chart=OPENBAO_CHART_NAME,
            version=OPENBAO_CHART_VERSION,
            namespace=OPENBAO_NAMESPACE,
            create_namespace=False,
            repository_opts=k8s.helm.v3.RepositoryOptsArgs(repo=OPENBAO_CHART_REPO),
            values=build_openbao_helm_values(replicas=args.replicas, raft_volume_size=args.raft_volume_size),
            opts=child_opts(depends_on=[*base_deps, self.raft_storage_class]),
        )

        self.vso_release = k8s.helm.v3.Release(
            "vault-secrets-operator",
            name=VSO_RELEASE_NAME,
            chart=VSO_CHART_NAME,
            version=VSO_CHART_VERSION,
            namespace=OPENBAO_NAMESPACE,
            create_namespace=False,
            repository_opts=k8s.helm.v3.RepositoryOptsArgs(repo=VSO_CHART_REPO),
            values=build_vso_helm_values(),
            opts=child_opts(depends_on=[self.openbao_release]),
        )

        connection_manifest = build_default_vault_connection_manifest()
        self.default_vault_connection = k8s.apiextensions.CustomResource(
            "default-vault-connection",
            api_version=connection_manifest["apiVersion"],
            kind=connection_manifest["kind"],
            metadata=connection_manifest["metadata"],
            spec=connection_manifest["spec"],
            opts=child_opts(depends_on=[self.vso_release]),
        )

        service_account_manifest = build_backup_service_account_manifest()
        self.backup_service_account = k8s.core.v1.ServiceAccount(
            "openbao-backup-sa",
            metadata=service_account_manifest["metadata"],
            automount_service_account_token=service_account_manifest["automountServiceAccountToken"],
            opts=child_opts(depends_on=base_deps or None),
        )

        cronjob_manifest = build_raft_backup_cronjob_manifest(schedule=args.backup_schedule)
        self.backup_cronjob = k8s.batch.v1.CronJob(
            OPENBAO_BACKUP_CRONJOB_NAME,
            metadata=cronjob_manifest["metadata"],
            spec=cronjob_manifest["spec"],
            opts=child_opts(depends_on=[self.openbao_release, self.backup_service_account]),
        )

        self.register_outputs(
            {
                "openbaoAddress": OPENBAO_ACTIVE_SERVICE_URL,
                "openbaoPublicUrl": f"https://{args.public_host}",
                "openbaoHelmVersion": OPENBAO_CHART_VERSION,
                "vsoHelmVersion": VSO_CHART_VERSION,
                "raftBackupBucketPath": OPENBAO_SNAPSHOT_S3_URI,
            }
        )


class OpenBaoPublicRoutes(pulumi.ComponentResource):
    """HTTPS-only DNS-01 TLS certificate and allowlisted machine/CLI API route for OpenBao.

    Provisioned after `CertIssuersStack` so `openbao.oa.dev` issues its certificate via
    `letsencrypt-dns01-prod` with zero port-80 HTTP-01 exposure and exposes only the
    allowlisted machine/CLI endpoints (blocking `/ui/*` and `/v1/sys/*` at Traefik).
    """

    def __init__(
        self,
        name: str,
        *,
        k8s_provider: pulumi.ProviderResource,
        cluster_issuer: str,
        ingress_class: str,
        depends_on: list[pulumi.Resource] | None = None,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:control-plane:OpenBaoPublicRoutes", name, None, opts)

        def child_opts(*, extra_deps: list[pulumi.Resource] | None = None) -> pulumi.ResourceOptions:
            deps = [*(depends_on or ()), *(extra_deps or ())]
            return pulumi.ResourceOptions(parent=self, provider=k8s_provider, depends_on=deps or None)

        spokes_mw_manifest = build_openbao_spokes_ipallowlist_middleware_manifest()
        self.spokes_ipallowlist_middleware = k8s.apiextensions.CustomResource(
            "openbao-cw-spokes-ipallowlist",
            api_version=spokes_mw_manifest["apiVersion"],
            kind=spokes_mw_manifest["kind"],
            metadata=spokes_mw_manifest["metadata"],
            spec=spokes_mw_manifest["spec"],
            opts=child_opts(),
        )

        api_cert_manifest = build_openbao_certificate_manifest(
            name=OPENBAO_API_TLS_CERTIFICATE_NAME,
            host=OPENBAO_PUBLIC_HOST,
            tls_secret=OPENBAO_API_TLS_SECRET_NAME,
            cluster_issuer=cluster_issuer,
        )
        self.api_certificate = k8s.apiextensions.CustomResource(
            "openbao-api-certificate",
            api_version=api_cert_manifest["apiVersion"],
            kind=api_cert_manifest["kind"],
            metadata=api_cert_manifest["metadata"],
            spec=api_cert_manifest["spec"],
            opts=child_opts(),
        )

        api_route_manifest = build_openbao_api_ingress_route_manifest(ingress_class=ingress_class)
        self.api_ingress_route = k8s.apiextensions.CustomResource(
            "openbao-api-ingress-route",
            api_version=api_route_manifest["apiVersion"],
            kind=api_route_manifest["kind"],
            metadata=api_route_manifest["metadata"],
            spec=api_route_manifest["spec"],
            opts=child_opts(extra_deps=[self.api_certificate, self.spokes_ipallowlist_middleware]),
        )

        self.register_outputs({"openbaoApiHost": OPENBAO_PUBLIC_HOST})
