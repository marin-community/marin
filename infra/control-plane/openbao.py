# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenBao HA (Raft), Vault Secrets Operator (VSO), and Raft backup CronJob.

Deploys the control-plane secrets store onto the tainted control-plane NodePool
in namespace `openbao`, exposes `openbao.oa.dev` via Traefik + cert-manager,
configures a default VSO `VaultConnection`, and schedules Raft snapshot backups
to the configured S3-compatible bucket (CoreWeave `marin-us-east-02a` via
`cwobject.com` in the checked-in stack).
"""

from dataclasses import dataclass
from typing import Any

import pulumi
import pulumi_kubernetes as k8s
from cloudflare_access import OPENBAO_PUBLIC_HOST  # pyrefly: ignore[missing-import]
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

OPENBAO_CLI_IMAGE = "ghcr.io/openbao/openbao:2.2.1"
PYTHON_SLIM_IMAGE = "python:3.12-slim"
AWS_CLI_IMAGE = "amazon/aws-cli:2.27.3"

OPENBAO_ACTIVE_SERVICE_URL = f"http://openbao-active.{OPENBAO_NAMESPACE}.svc.cluster.local:{OPENBAO_API_PORT}"
# Distinct cert/secret name so rollout issues cleanly alongside legacy `Ingress/openbao`
# (whose cert-manager ingress-shim owns `Certificate/openbao-tls`).
OPENBAO_API_TLS_SECRET_NAME = "openbao-api-tls"
OPENBAO_API_TLS_CERTIFICATE_NAME = "openbao-api-tls"
OPENBAO_API_INGRESS_ROUTE_NAME = "openbao-api"
OPENBAO_CW_SPOKES_MIDDLEWARE_NAME = "openbao-cw-spokes-ipallowlist"
OPENBAO_BACKUP_SERVICE_ACCOUNT = "openbao-backup"
OPENBAO_BACKUP_ROLE = "snapshot-backup"
OPENBAO_BACKUP_CW_OIDC_ROLE = "cw-openbao-backup"
OPENBAO_BACKUP_CW_EXCHANGE_URL = "https://api.coreweave.com/v1/cwobject/temporary-credentials/oidc"
OPENBAO_BACKUP_CW_ORG_ID = "208261"
OPENBAO_BACKUP_CW_CRED_TTL = 3600
OPENBAO_BACKUP_UID = 1000
OPENBAO_BACKUP_SCHEDULE = "0 */6 * * *"
OPENBAO_REPLICAS = 3

_MINT_CW_S3_CREDS_SCRIPT = """import json, os, urllib.request
from pathlib import Path

token = Path(os.environ["CW_OIDC_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
if not token:
    raise SystemExit("empty OIDC token")
payload = json.dumps({
    "oidcToken": token,
    "orgId": os.environ["CW_ORG_ID"],
    "durationSeconds": int(os.environ["CW_CRED_TTL"]),
}).encode("utf-8")
req = urllib.request.Request(
    os.environ["CW_OIDC_EXCHANGE_URL"],
    data=payload,
    headers={
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "marin-openbao-backup/1.0",
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=15) as resp:
    data = json.loads(resp.read().decode("utf-8"))
creds = data.get("credentials") or data.get("Credentials") or data
access_key = next((creds[k] for k in ("accessKeyId", "access_key_id", "AccessKeyId") if creds.get(k)), "")
secret_key = next(
    (creds[k] for k in ("secretKey", "secretAccessKey", "secret_access_key", "SecretAccessKey") if creds.get(k)),
    "",
)
if not access_key or not secret_key:
    raise SystemExit(f"incomplete temporary S3 credentials (keys: {sorted(creds)})")
session_token = next(
    (
        creds.get(k) or data.get(k)
        for k in ("sessionToken", "session_token", "SessionToken")
        if creds.get(k) or data.get(k)
    ),
    "",
)
lines = [
    "[default]",
    f"aws_access_key_id = {access_key}",
    f"aws_secret_access_key = {secret_key}",
]
if session_token:
    lines.append(f"aws_session_token = {session_token}")
out_path = os.environ["AWS_SHARED_CREDENTIALS_FILE"]
fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    fh.write("\\n".join(lines) + "\\n")
"""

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

    r2_endpoint: str
    r2_snapshot_bucket: str
    r2_snapshot_prefix: str = "openbao-snapshots"
    public_host: str = OPENBAO_PUBLIC_HOST
    replicas: int = OPENBAO_REPLICAS
    storage_size: str = "20Gi"
    backup_schedule: str = OPENBAO_BACKUP_SCHEDULE
    namespace_dependency: pulumi.Resource | None = None
    nodepool_dependency: pulumi.Resource | None = None

    def __post_init__(self) -> None:
        if self.replicas < 3 or self.replicas % 2 == 0:
            raise ValueError(f"OpenBao HA Raft requires an odd replica count >= 3, got {self.replicas}")
        if not self.r2_endpoint.startswith("https://"):
            raise ValueError(f"r2_endpoint must use https://, got {self.r2_endpoint!r}")
        if not self.r2_snapshot_bucket:
            raise ValueError("r2_snapshot_bucket must be non-empty")

    @property
    def snapshot_s3_uri(self) -> str:
        prefix = self.r2_snapshot_prefix.strip("/")
        if not prefix:
            return f"s3://{self.r2_snapshot_bucket}/"
        return f"s3://{self.r2_snapshot_bucket}/{prefix}/"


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
  path = "/openbao/data"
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
    storage_size: str = "20Gi",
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
            "dataStorage": {
                "enabled": True,
                "size": storage_size,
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


def build_raft_backup_cronjob_manifest(
    *,
    r2_endpoint: str,
    snapshot_s3_uri: str,
    schedule: str = OPENBAO_BACKUP_SCHEDULE,
    openbao_address: str = OPENBAO_ACTIVE_SERVICE_URL,
    service_account_name: str = OPENBAO_BACKUP_SERVICE_ACCOUNT,
    cw_oidc_role: str = OPENBAO_BACKUP_CW_OIDC_ROLE,
    cw_oidc_exchange_url: str = OPENBAO_BACKUP_CW_EXCHANGE_URL,
    cw_org_id: str = OPENBAO_BACKUP_CW_ORG_ID,
    cw_cred_ttl: int = OPENBAO_BACKUP_CW_CRED_TTL,
) -> dict[str, Any]:
    """Build the OpenBao Raft snapshot CronJob using CoreWeave OIDC WIF.

    Splits the pod into three least-privilege stages with in-memory credential
    handoff: `take-snapshot` authenticates to OpenBao via K8s SA JWT to save the
    Raft snapshot and mint a short-lived `cw-openbao-backup` OIDC JWT;
    `mint-s3-creds` exchanges that JWT for temporary CoreWeave S3 credentials;
    and `upload-snapshot` uploads the archive without seeing OpenBao tokens or
    static S3 keys.
    """
    snapshot_script = (
        "set -euo pipefail\n"
        "umask 077\n"
        'JWT="$(cat /var/run/secrets/kubernetes.io/serviceaccount/token)"\n'
        f'BAO_TOKEN="$(bao write -field=token auth/kubernetes/login role={OPENBAO_BACKUP_ROLE} jwt="$JWT")"\n'
        "export BAO_TOKEN\n"
        'STAMP="$(date -u +%Y%m%dT%H%M%SZ)"\n'
        'bao operator raft snapshot save "/snapshots/openbao-raft-${STAMP}.snap"\n'
        f'bao read -field=token "identity/oidc/token/{cw_oidc_role}" > /oidc/token\n'
        "bao token revoke -self >/dev/null || true\n"
    )
    upload_script = (
        "set -euo pipefail\n" f'aws s3 cp /snapshots/ "{snapshot_s3_uri}" --recursive --endpoint-url "$S3_ENDPOINT"\n'
    )
    restricted_security_context = {
        "runAsNonRoot": True,
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
    }
    return {
        "apiVersion": "batch/v1",
        "kind": "CronJob",
        "metadata": {
            "name": "openbao-raft-snapshot",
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
                    "template": {
                        "metadata": {
                            "labels": {
                                "app.kubernetes.io/name": "openbao-raft-snapshot",
                                PLANE_LABEL_KEY: PLANE_LABEL_VALUE,
                            }
                        },
                        "spec": {
                            "serviceAccountName": service_account_name,
                            "automountServiceAccountToken": True,
                            "restartPolicy": "OnFailure",
                            "securityContext": {
                                "runAsNonRoot": True,
                                "runAsUser": OPENBAO_BACKUP_UID,
                                "runAsGroup": OPENBAO_BACKUP_UID,
                                "fsGroup": OPENBAO_BACKUP_UID,
                                "seccompProfile": {"type": "RuntimeDefault"},
                            },
                            "nodeSelector": dict(CONTROL_PLANE_NODE_SELECTOR),
                            "tolerations": [dict(t) for t in CONTROL_PLANE_TOLERATIONS],
                            "volumes": [
                                {"name": "snapshots", "emptyDir": {}},
                                {"name": "oidc-token", "emptyDir": {"medium": "Memory"}},
                                {"name": "aws-creds", "emptyDir": {"medium": "Memory"}},
                            ],
                            "initContainers": [
                                {
                                    "name": "take-snapshot",
                                    "image": OPENBAO_CLI_IMAGE,
                                    "command": ["sh", "-c", snapshot_script],
                                    "env": [
                                        {"name": "BAO_ADDR", "value": openbao_address},
                                    ],
                                    "volumeMounts": [
                                        {"name": "snapshots", "mountPath": "/snapshots"},
                                        {"name": "oidc-token", "mountPath": "/oidc"},
                                    ],
                                    "securityContext": dict(restricted_security_context),
                                },
                                {
                                    "name": "mint-s3-creds",
                                    "image": PYTHON_SLIM_IMAGE,
                                    "command": ["python3", "-c", _MINT_CW_S3_CREDS_SCRIPT],
                                    "env": [
                                        {"name": "CW_OIDC_TOKEN_PATH", "value": "/oidc/token"},
                                        {"name": "CW_OIDC_EXCHANGE_URL", "value": cw_oidc_exchange_url},
                                        {"name": "CW_ORG_ID", "value": cw_org_id},
                                        {"name": "CW_CRED_TTL", "value": str(cw_cred_ttl)},
                                        {"name": "AWS_SHARED_CREDENTIALS_FILE", "value": "/aws/credentials"},
                                    ],
                                    "volumeMounts": [
                                        {"name": "oidc-token", "mountPath": "/oidc", "readOnly": True},
                                        {"name": "aws-creds", "mountPath": "/aws"},
                                    ],
                                    "securityContext": dict(restricted_security_context),
                                },
                            ],
                            "containers": [
                                {
                                    "name": "upload-snapshot",
                                    "image": AWS_CLI_IMAGE,
                                    "command": ["sh", "-c", upload_script],
                                    "env": [
                                        {"name": "S3_ENDPOINT", "value": r2_endpoint},
                                        {"name": "AWS_SHARED_CREDENTIALS_FILE", "value": "/aws/credentials"},
                                        {"name": "AWS_CONFIG_FILE", "value": "/dev/null"},
                                        {"name": "AWS_DEFAULT_REGION", "value": "auto"},
                                        {"name": "AWS_EC2_METADATA_DISABLED", "value": "true"},
                                    ],
                                    "volumeMounts": [
                                        {"name": "snapshots", "mountPath": "/snapshots", "readOnly": True},
                                        {"name": "aws-creds", "mountPath": "/aws", "readOnly": True},
                                    ],
                                    "securityContext": dict(restricted_security_context),
                                }
                            ],
                        },
                    },
                }
            },
        },
    }


class OpenBaoStack(pulumi.ComponentResource):
    """OpenBao 3-node HA Raft cluster, Traefik Ingress, VSO, and R2 backup CronJob."""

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

        self.openbao_release = k8s.helm.v3.Release(
            "openbao",
            name=OPENBAO_RELEASE_NAME,
            chart=OPENBAO_CHART_NAME,
            version=OPENBAO_CHART_VERSION,
            namespace=OPENBAO_NAMESPACE,
            create_namespace=False,
            repository_opts=k8s.helm.v3.RepositoryOptsArgs(repo=OPENBAO_CHART_REPO),
            values=build_openbao_helm_values(replicas=args.replicas, storage_size=args.storage_size),
            opts=child_opts(depends_on=base_deps or None),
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

        self.backup_service_account = k8s.core.v1.ServiceAccount(
            "openbao-backup-sa",
            metadata={
                "name": OPENBAO_BACKUP_SERVICE_ACCOUNT,
                "namespace": OPENBAO_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            automount_service_account_token=True,
            opts=child_opts(depends_on=base_deps or None),
        )

        cronjob_manifest = build_raft_backup_cronjob_manifest(
            r2_endpoint=args.r2_endpoint,
            snapshot_s3_uri=args.snapshot_s3_uri,
            schedule=args.backup_schedule,
        )
        self.backup_cronjob = k8s.batch.v1.CronJob(
            "openbao-raft-snapshot",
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
                "raftBackupBucketPath": args.snapshot_s3_uri,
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
