# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""cert-manager ACME DNS-01 ClusterIssuers and namespace-scoped OpenBao PKI Issuers.

Public TLS uses cluster-wide ACME DNS-01 `ClusterIssuer`s (`letsencrypt-dns01-prod` /
`letsencrypt-dns01-staging`) backed by a VSO-synced Cloudflare DNS-01 API token.

Internal TLS and PostgreSQL mTLS deliberately do NOT expose cluster-wide OpenBao PKI
`ClusterIssuer`s. Instead, each namespace receives a dedicated namespace-scoped `Issuer`,
ServiceAccount, and single-SA TokenRequest Role bound to a matching OpenBao Kubernetes
auth role and PKI role, so a workload or `CertificateRequest` in one namespace cannot
mint certificates for another namespace's DNS names or database roles.
"""

from dataclasses import dataclass
from typing import Any

import pulumi
import pulumi_kubernetes as k8s
from openbao import OPENBAO_ACTIVE_SERVICE_URL  # pyrefly: ignore[missing-import]
from substrate import (  # pyrefly: ignore[missing-import]
    CERT_MANAGER_NAMESPACE,
    GRAFANA_NAMESPACE,
    PLANE_LABEL_KEY,
    PLANE_LABEL_VALUE,
)

CERT_MANAGER_CONTROLLER_SA = "cert-manager"
CERT_MANAGER_DNS01_SA = "cert-manager-dns01"
CERT_MANAGER_DNS01_VAULT_AUTH = "cert-manager-dns01-auth"
CERT_MANAGER_DNS01_VAULT_ROLE = "cert-manager-dns01"

CLOUDFLARE_DNS01_SECRET_NAME = "cloudflare-dns01-api-token"
CLOUDFLARE_DNS01_VAULT_PATH = "cert-manager/cloudflare-dns"
CLOUDFLARE_DNS01_SECRET_KEY = "api_token"

ACME_DEFAULT_EMAIL = "ops@openathena.ai"
LETSENCRYPT_PROD_SERVER = "https://acme-v02.api.letsencrypt.org/directory"
LETSENCRYPT_STAGING_SERVER = "https://acme-staging-v02.api.letsencrypt.org/directory"

LETSENCRYPT_DNS01_PROD_ISSUER = "letsencrypt-dns01-prod"
LETSENCRYPT_DNS01_STAGING_ISSUER = "letsencrypt-dns01-staging"

OPENBAO_POSTGRES_CLIENT_ISSUER = "openbao-postgres-client"
OPENBAO_POSTGRES_SERVER_ISSUER = "openbao-postgres-server"
OPENBAO_POSTGRES_REPLICATION_ISSUER = "openbao-postgres-replication"

GRAFANA_PKI_SERVICE_ACCOUNT = "cert-manager-pg-client"
GRAFANA_PKI_VAULT_ROLE = "cert-manager-pg-grafana"
GRAFANA_PKI_SIGN_PATH = "pki_pg_client/sign/grafana"

OPENBAO_K8S_AUTH_MOUNT_PATH = "/v1/auth/kubernetes"
OPENBAO_VAULT_AUDIENCE = "vault"


@dataclass(frozen=True)
class CertIssuersStackArgs:
    """Arguments for deploying ACME DNS-01 ClusterIssuers and Grafana's OpenBao PKI Issuer."""

    acme_email: str = ACME_DEFAULT_EMAIL
    openbao_server: str = OPENBAO_ACTIVE_SERVICE_URL
    vso_dependency: pulumi.Resource | None = None
    grafana_namespace_dependency: pulumi.Resource | None = None

    def __post_init__(self) -> None:
        if not self.acme_email or "@" not in self.acme_email:
            raise ValueError(f"acme_email must be a valid email address, got {self.acme_email!r}")
        if not self.openbao_server.startswith(("http://", "https://")):
            raise ValueError(f"openbao_server must be an http(s) URL, got {self.openbao_server!r}")


@dataclass(frozen=True)
class NamespacedOpenBaoIssuerSpec:
    """Specification for a namespace-scoped OpenBao PKI `Issuer` and its TokenRequest RBAC."""

    issuer_name: str
    namespace: str
    service_account: str
    vault_role: str
    pki_sign_path: str
    token_role_name: str = "cert-manager-pki-token-request"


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


def build_namespaced_vault_pki_issuer_manifest(
    spec: NamespacedOpenBaoIssuerSpec,
    *,
    server: str = OPENBAO_ACTIVE_SERVICE_URL,
) -> dict[str, Any]:
    """Build a namespace-scoped OpenBao PKI `Issuer` using projected SA tokens."""
    return {
        "apiVersion": "cert-manager.io/v1",
        "kind": "Issuer",
        "metadata": {
            "name": spec.issuer_name,
            "namespace": spec.namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "vault": {
                "server": server,
                "path": spec.pki_sign_path,
                "auth": {
                    "kubernetes": {
                        "mountPath": OPENBAO_K8S_AUTH_MOUNT_PATH,
                        "role": spec.vault_role,
                        "serviceAccountRef": {
                            "name": spec.service_account,
                            "audiences": [OPENBAO_VAULT_AUDIENCE],
                        },
                    }
                },
            }
        },
    }


class NamespacedOpenBaoIssuer(pulumi.ComponentResource):
    """Namespace-scoped OpenBao PKI `Issuer` with dedicated SA and single-SA TokenRequest RBAC."""

    def __init__(
        self,
        name: str,
        spec: NamespacedOpenBaoIssuerSpec,
        *,
        openbao_server: str = OPENBAO_ACTIVE_SERVICE_URL,
        k8s_provider: pulumi.ProviderResource,
        namespace_dependency: pulumi.Resource | None = None,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:control-plane:NamespacedOpenBaoIssuer", name, None, opts)

        base_deps = [namespace_dependency] if namespace_dependency is not None else None

        def child_opts(*, depends_on: list[pulumi.Resource] | None = None) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(
                parent=self,
                provider=k8s_provider,
                depends_on=depends_on,
            )

        self.service_account = k8s.core.v1.ServiceAccount(
            f"{name}-sa",
            metadata=k8s.meta.v1.ObjectMetaArgs(
                name=spec.service_account,
                namespace=spec.namespace,
                labels={PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            ),
            automount_service_account_token=False,
            opts=child_opts(depends_on=base_deps),
        )

        self.token_role = k8s.rbac.v1.Role(
            f"{name}-token-role",
            metadata=k8s.meta.v1.ObjectMetaArgs(
                name=spec.token_role_name,
                namespace=spec.namespace,
                labels={PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            ),
            rules=[
                k8s.rbac.v1.PolicyRuleArgs(
                    api_groups=[""],
                    resources=["serviceaccounts/token"],
                    resource_names=[spec.service_account],
                    verbs=["create"],
                )
            ],
            opts=child_opts(depends_on=[self.service_account]),
        )

        self.token_role_binding = k8s.rbac.v1.RoleBinding(
            f"{name}-token-rolebinding",
            metadata=k8s.meta.v1.ObjectMetaArgs(
                name=spec.token_role_name,
                namespace=spec.namespace,
                labels={PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            ),
            subjects=[
                k8s.rbac.v1.SubjectArgs(
                    kind="ServiceAccount",
                    name=CERT_MANAGER_CONTROLLER_SA,
                    namespace=CERT_MANAGER_NAMESPACE,
                )
            ],
            role_ref=k8s.rbac.v1.RoleRefArgs(
                api_group="rbac.authorization.k8s.io",
                kind="Role",
                name=spec.token_role_name,
            ),
            opts=child_opts(depends_on=[self.token_role]),
        )

        issuer_manifest = build_namespaced_vault_pki_issuer_manifest(spec, server=openbao_server)
        self.issuer = k8s.apiextensions.CustomResource(
            f"{name}-issuer",
            api_version=issuer_manifest["apiVersion"],
            kind=issuer_manifest["kind"],
            metadata=issuer_manifest["metadata"],
            spec=issuer_manifest["spec"],
            opts=child_opts(depends_on=[self.token_role_binding]),
        )

        self.register_outputs({"issuerName": f"{spec.namespace}/{spec.issuer_name}"})


class CertIssuersStack(pulumi.ComponentResource):
    """Cloudflare DNS-01 ACME ClusterIssuers and control-plane namespace-scoped OpenBao PKI Issuers."""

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

        def create_custom_resource(
            resource_name: str,
            manifest: dict[str, Any],
            *,
            depends_on: list[pulumi.Resource],
        ) -> k8s.apiextensions.CustomResource:
            return k8s.apiextensions.CustomResource(
                resource_name,
                api_version=manifest["apiVersion"],
                kind=manifest["kind"],
                metadata=manifest["metadata"],
                spec=manifest["spec"],
                opts=child_opts(depends_on=depends_on),
            )

        self.dns01_service_account = k8s.core.v1.ServiceAccount(
            "cert-manager-dns01-sa",
            metadata=k8s.meta.v1.ObjectMetaArgs(
                name=CERT_MANAGER_DNS01_SA,
                namespace=CERT_MANAGER_NAMESPACE,
                labels={PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            ),
            automount_service_account_token=False,
            opts=child_opts(),
        )

        vso_deps: list[pulumi.Resource] = [self.dns01_service_account]
        if args.vso_dependency is not None:
            vso_deps.append(args.vso_dependency)

        self.dns01_vault_auth = create_custom_resource(
            "cert-manager-dns01-vault-auth",
            build_cert_manager_dns01_vault_auth_manifest(),
            depends_on=vso_deps,
        )

        self.cloudflare_dns01_secret = create_custom_resource(
            "vss-cloudflare-dns01-api-token",
            build_cert_manager_cloudflare_secret_manifest(),
            depends_on=[self.dns01_vault_auth],
        )

        acme_specs: tuple[tuple[str, str, str, str], ...] = (
            (
                "letsencrypt_dns01_prod",
                "clusterissuer-letsencrypt-dns01-prod",
                LETSENCRYPT_DNS01_PROD_ISSUER,
                LETSENCRYPT_PROD_SERVER,
            ),
            (
                "letsencrypt_dns01_staging",
                "clusterissuer-letsencrypt-dns01-staging",
                LETSENCRYPT_DNS01_STAGING_ISSUER,
                LETSENCRYPT_STAGING_SERVER,
            ),
        )
        created_acme: dict[str, k8s.apiextensions.CustomResource] = {}
        for attr_name, resource_name, issuer_name, server in acme_specs:
            manifest = build_acme_dns01_cluster_issuer_manifest(
                name=issuer_name,
                server=server,
                email=args.acme_email,
            )
            created_acme[attr_name] = create_custom_resource(
                resource_name,
                manifest,
                depends_on=[self.cloudflare_dns01_secret],
            )

        self.letsencrypt_dns01_prod = created_acme["letsencrypt_dns01_prod"]
        self.letsencrypt_dns01_staging = created_acme["letsencrypt_dns01_staging"]

        self.grafana_postgres_issuer = NamespacedOpenBaoIssuer(
            "grafana-postgres-client",
            NamespacedOpenBaoIssuerSpec(
                issuer_name=OPENBAO_POSTGRES_CLIENT_ISSUER,
                namespace=GRAFANA_NAMESPACE,
                service_account=GRAFANA_PKI_SERVICE_ACCOUNT,
                vault_role=GRAFANA_PKI_VAULT_ROLE,
                pki_sign_path=GRAFANA_PKI_SIGN_PATH,
            ),
            openbao_server=args.openbao_server,
            k8s_provider=k8s_provider,
            namespace_dependency=args.grafana_namespace_dependency,
            opts=pulumi.ResourceOptions(parent=self),
        )

        self.issuer_names: tuple[str, ...] = (
            LETSENCRYPT_DNS01_PROD_ISSUER,
            LETSENCRYPT_DNS01_STAGING_ISSUER,
        )
        self.namespaced_issuer_names: tuple[str, ...] = (f"{GRAFANA_NAMESPACE}/{OPENBAO_POSTGRES_CLIENT_ISSUER}",)
        self.register_outputs(
            {
                "certClusterIssuers": list(self.issuer_names),
                "certNamespacedIssuers": list(self.namespaced_issuer_names),
            }
        )
