# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cluster-wide cert-manager ClusterIssuers backed by Cloudflare DNS-01 and OpenBao PKI.

Provisions least-privilege `cert-manager` ServiceAccounts, TokenRequest RBAC,
Vault Secrets Operator (VSO) sync for the Cloudflare DNS-01 API token, and
`ClusterIssuer` resources:
- `letsencrypt-dns01-prod` / `letsencrypt-dns01-staging`: public TLS via ACME DNS-01
  (supports wildcard certificates and hostnames behind Cloudflare Access).
- `openbao-internal-pki`: internal service TLS signed by OpenBao `pki_int/sign/marin-internal`.
- `openbao-postgres-client`: PostgreSQL mTLS client certificates signed by OpenBao
  `pki_int/sign/postgres-client` (restricted to explicit non-superuser DB roles).
"""

from dataclasses import dataclass
from typing import Any

import pulumi
import pulumi_kubernetes as k8s
from openbao import OPENBAO_ACTIVE_SERVICE_URL  # pyrefly: ignore[missing-import]
from substrate import (  # pyrefly: ignore[missing-import]
    CERT_MANAGER_NAMESPACE,
    PLANE_LABEL_KEY,
    PLANE_LABEL_VALUE,
)

CERT_MANAGER_CONTROLLER_SA = "cert-manager"
CERT_MANAGER_DNS01_SA = "cert-manager-dns01"
CERT_MANAGER_PKI_SA = "cert-manager-pki"
CERT_MANAGER_DNS01_VAULT_AUTH = "cert-manager-dns01-auth"
CERT_MANAGER_DNS01_VAULT_ROLE = "cert-manager-dns01"
CERT_MANAGER_PKI_VAULT_ROLE = "cert-manager-pki"
CERT_MANAGER_PKI_TOKEN_ROLE_NAME = "cert-manager-pki-token-request"

CLOUDFLARE_DNS01_SECRET_NAME = "cloudflare-dns01-api-token"
CLOUDFLARE_DNS01_VAULT_PATH = "cert-manager/cloudflare-dns"
CLOUDFLARE_DNS01_SECRET_KEY = "api_token"

ACME_DEFAULT_EMAIL = "ops@openathena.ai"
LETSENCRYPT_PROD_SERVER = "https://acme-v02.api.letsencrypt.org/directory"
LETSENCRYPT_STAGING_SERVER = "https://acme-staging-v02.api.letsencrypt.org/directory"

LETSENCRYPT_DNS01_PROD_ISSUER = "letsencrypt-dns01-prod"
LETSENCRYPT_DNS01_STAGING_ISSUER = "letsencrypt-dns01-staging"
OPENBAO_INTERNAL_PKI_ISSUER = "openbao-internal-pki"
OPENBAO_POSTGRES_CLIENT_ISSUER = "openbao-postgres-client"

OPENBAO_INTERNAL_PKI_SIGN_PATH = "pki_int/sign/marin-internal"
OPENBAO_POSTGRES_CLIENT_SIGN_PATH = "pki_int/sign/postgres-client"
OPENBAO_K8S_AUTH_MOUNT_PATH = "/v1/auth/kubernetes"
OPENBAO_VAULT_AUDIENCE = "vault"


@dataclass(frozen=True)
class CertIssuersStackArgs:
    """Arguments for deploying the control-plane cert-manager ClusterIssuers."""

    acme_email: str = ACME_DEFAULT_EMAIL
    openbao_server: str = OPENBAO_ACTIVE_SERVICE_URL
    vso_dependency: pulumi.Resource | None = None

    def __post_init__(self) -> None:
        if not self.acme_email or "@" not in self.acme_email:
            raise ValueError(f"acme_email must be a valid email address, got {self.acme_email!r}")
        if not self.openbao_server.startswith(("http://", "https://")):
            raise ValueError(f"openbao_server must be an http(s) URL, got {self.openbao_server!r}")


def build_cert_manager_dns01_vault_auth_manifest() -> dict[str, Any]:
    """Build the VSO `VaultAuth` binding `cert-manager-dns01` SA to OpenBao."""
    return {
        "apiVersion": "secrets.hashicorp.com/v1beta1",
        "kind": "VaultAuth",
        "metadata": {
            "name": CERT_MANAGER_DNS01_VAULT_AUTH,
            "namespace": CERT_MANAGER_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "vaultConnectionRef": "openbao/default",
            "method": "kubernetes",
            "mount": "kubernetes",
            "kubernetes": {
                "role": CERT_MANAGER_DNS01_VAULT_ROLE,
                "serviceAccount": CERT_MANAGER_DNS01_SA,
                "audiences": [OPENBAO_VAULT_AUDIENCE],
            },
        },
    }


def build_cert_manager_cloudflare_secret_manifest() -> dict[str, Any]:
    """Build the VSO `VaultStaticSecret` syncing the Cloudflare DNS-01 token."""
    return {
        "apiVersion": "secrets.hashicorp.com/v1beta1",
        "kind": "VaultStaticSecret",
        "metadata": {
            "name": CLOUDFLARE_DNS01_SECRET_NAME,
            "namespace": CERT_MANAGER_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "vaultAuthRef": CERT_MANAGER_DNS01_VAULT_AUTH,
            "mount": "secret",
            "type": "kv-v2",
            "path": CLOUDFLARE_DNS01_VAULT_PATH,
            "refreshAfter": "5m",
            "destination": {
                "create": True,
                "name": CLOUDFLARE_DNS01_SECRET_NAME,
            },
        },
    }


def build_cert_manager_pki_token_role_manifest() -> dict[str, Any]:
    """Build the Role allowing cert-manager to mint short-lived tokens for `cert-manager-pki`."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {
            "name": CERT_MANAGER_PKI_TOKEN_ROLE_NAME,
            "namespace": CERT_MANAGER_NAMESPACE,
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


def build_cert_manager_pki_token_rolebinding_manifest() -> dict[str, Any]:
    """Bind the cert-manager controller SA to `cert-manager-pki-token-request`."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "RoleBinding",
        "metadata": {
            "name": CERT_MANAGER_PKI_TOKEN_ROLE_NAME,
            "namespace": CERT_MANAGER_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "subjects": [
            {
                "kind": "ServiceAccount",
                "name": CERT_MANAGER_CONTROLLER_SA,
                "namespace": CERT_MANAGER_NAMESPACE,
            }
        ],
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": CERT_MANAGER_PKI_TOKEN_ROLE_NAME,
        },
    }


def build_acme_dns01_cluster_issuer_manifest(
    *,
    name: str,
    server: str,
    email: str = ACME_DEFAULT_EMAIL,
    secret_name: str = CLOUDFLARE_DNS01_SECRET_NAME,
    secret_key: str = CLOUDFLARE_DNS01_SECRET_KEY,
) -> dict[str, Any]:
    """Build a Cloudflare DNS-01 ACME `ClusterIssuer` manifest."""
    return {
        "apiVersion": "cert-manager.io/v1",
        "kind": "ClusterIssuer",
        "metadata": {
            "name": name,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "acme": {
                "email": email,
                "server": server,
                "privateKeySecretRef": {"name": f"{name}-account-key"},
                "solvers": [
                    {
                        "dns01": {
                            "cloudflare": {
                                "apiTokenSecretRef": {
                                    "name": secret_name,
                                    "key": secret_key,
                                }
                            }
                        }
                    }
                ],
            }
        },
    }


def build_vault_pki_cluster_issuer_manifest(
    *,
    name: str,
    pki_sign_path: str,
    server: str = OPENBAO_ACTIVE_SERVICE_URL,
    role: str = CERT_MANAGER_PKI_VAULT_ROLE,
    service_account: str = CERT_MANAGER_PKI_SA,
) -> dict[str, Any]:
    """Build an OpenBao PKI `ClusterIssuer` using projected Kubernetes ServiceAccount tokens."""
    return {
        "apiVersion": "cert-manager.io/v1",
        "kind": "ClusterIssuer",
        "metadata": {
            "name": name,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "vault": {
                "server": server,
                "path": pki_sign_path,
                "auth": {
                    "kubernetes": {
                        "mountPath": OPENBAO_K8S_AUTH_MOUNT_PATH,
                        "role": role,
                        "serviceAccountRef": {
                            "name": service_account,
                            "audiences": [OPENBAO_VAULT_AUDIENCE],
                        },
                    }
                },
            }
        },
    }


class CertIssuersStack(pulumi.ComponentResource):
    """Cloudflare DNS-01 ACME and OpenBao PKI ClusterIssuers for `cw-us-east-02a`."""

    def __init__(
        self,
        name: str,
        args: CertIssuersStackArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:control-plane:CertIssuersStack", name, None, opts)

        def child_opts(*, depends_on: list[pulumi.Resource] | None = None) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(
                parent=self,
                provider=k8s_provider,
                depends_on=depends_on,
            )

        self.dns01_service_account = k8s.core.v1.ServiceAccount(
            "cert-manager-dns01-sa",
            metadata={
                "name": CERT_MANAGER_DNS01_SA,
                "namespace": CERT_MANAGER_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            automount_service_account_token=False,
            opts=child_opts(),
        )

        self.pki_service_account = k8s.core.v1.ServiceAccount(
            "cert-manager-pki-sa",
            metadata={
                "name": CERT_MANAGER_PKI_SA,
                "namespace": CERT_MANAGER_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            automount_service_account_token=False,
            opts=child_opts(),
        )

        token_role_manifest = build_cert_manager_pki_token_role_manifest()
        self.pki_token_role = k8s.rbac.v1.Role(
            "cert-manager-pki-token-role",
            metadata=token_role_manifest["metadata"],
            rules=token_role_manifest["rules"],
            opts=child_opts(depends_on=[self.pki_service_account]),
        )

        token_rb_manifest = build_cert_manager_pki_token_rolebinding_manifest()
        self.pki_token_role_binding = k8s.rbac.v1.RoleBinding(
            "cert-manager-pki-token-rolebinding",
            metadata=token_rb_manifest["metadata"],
            subjects=token_rb_manifest["subjects"],
            role_ref=token_rb_manifest["roleRef"],
            opts=child_opts(depends_on=[self.pki_token_role]),
        )

        vso_deps: list[pulumi.Resource] = [self.dns01_service_account]
        if args.vso_dependency is not None:
            vso_deps.append(args.vso_dependency)

        dns01_vault_auth_manifest = build_cert_manager_dns01_vault_auth_manifest()
        self.dns01_vault_auth = k8s.apiextensions.CustomResource(
            "cert-manager-dns01-vault-auth",
            api_version=dns01_vault_auth_manifest["apiVersion"],
            kind=dns01_vault_auth_manifest["kind"],
            metadata=dns01_vault_auth_manifest["metadata"],
            spec=dns01_vault_auth_manifest["spec"],
            opts=child_opts(depends_on=vso_deps),
        )

        cf_secret_manifest = build_cert_manager_cloudflare_secret_manifest()
        self.cloudflare_dns01_secret = k8s.apiextensions.CustomResource(
            "vss-cloudflare-dns01-api-token",
            api_version=cf_secret_manifest["apiVersion"],
            kind=cf_secret_manifest["kind"],
            metadata=cf_secret_manifest["metadata"],
            spec=cf_secret_manifest["spec"],
            opts=child_opts(depends_on=[self.dns01_vault_auth]),
        )

        prod_dns01_manifest = build_acme_dns01_cluster_issuer_manifest(
            name=LETSENCRYPT_DNS01_PROD_ISSUER,
            server=LETSENCRYPT_PROD_SERVER,
            email=args.acme_email,
        )
        self.letsencrypt_dns01_prod = k8s.apiextensions.CustomResource(
            "clusterissuer-letsencrypt-dns01-prod",
            api_version=prod_dns01_manifest["apiVersion"],
            kind=prod_dns01_manifest["kind"],
            metadata=prod_dns01_manifest["metadata"],
            spec=prod_dns01_manifest["spec"],
            opts=child_opts(depends_on=[self.cloudflare_dns01_secret]),
        )

        staging_dns01_manifest = build_acme_dns01_cluster_issuer_manifest(
            name=LETSENCRYPT_DNS01_STAGING_ISSUER,
            server=LETSENCRYPT_STAGING_SERVER,
            email=args.acme_email,
        )
        self.letsencrypt_dns01_staging = k8s.apiextensions.CustomResource(
            "clusterissuer-letsencrypt-dns01-staging",
            api_version=staging_dns01_manifest["apiVersion"],
            kind=staging_dns01_manifest["kind"],
            metadata=staging_dns01_manifest["metadata"],
            spec=staging_dns01_manifest["spec"],
            opts=child_opts(depends_on=[self.cloudflare_dns01_secret]),
        )

        internal_pki_manifest = build_vault_pki_cluster_issuer_manifest(
            name=OPENBAO_INTERNAL_PKI_ISSUER,
            pki_sign_path=OPENBAO_INTERNAL_PKI_SIGN_PATH,
            server=args.openbao_server,
        )
        self.openbao_internal_pki = k8s.apiextensions.CustomResource(
            "clusterissuer-openbao-internal-pki",
            api_version=internal_pki_manifest["apiVersion"],
            kind=internal_pki_manifest["kind"],
            metadata=internal_pki_manifest["metadata"],
            spec=internal_pki_manifest["spec"],
            opts=child_opts(depends_on=[self.pki_token_role_binding]),
        )

        pg_client_pki_manifest = build_vault_pki_cluster_issuer_manifest(
            name=OPENBAO_POSTGRES_CLIENT_ISSUER,
            pki_sign_path=OPENBAO_POSTGRES_CLIENT_SIGN_PATH,
            server=args.openbao_server,
        )
        self.openbao_postgres_client = k8s.apiextensions.CustomResource(
            "clusterissuer-openbao-postgres-client",
            api_version=pg_client_pki_manifest["apiVersion"],
            kind=pg_client_pki_manifest["kind"],
            metadata=pg_client_pki_manifest["metadata"],
            spec=pg_client_pki_manifest["spec"],
            opts=child_opts(depends_on=[self.pki_token_role_binding]),
        )

        self.issuer_names: tuple[str, ...] = (
            LETSENCRYPT_DNS01_PROD_ISSUER,
            LETSENCRYPT_DNS01_STAGING_ISSUER,
            OPENBAO_INTERNAL_PKI_ISSUER,
            OPENBAO_POSTGRES_CLIENT_ISSUER,
        )
        self.register_outputs({"certClusterIssuers": list(self.issuer_names)})
