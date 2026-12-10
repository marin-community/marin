# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""cert-manager ACME DNS-01 ClusterIssuers and namespace-scoped OpenBao PKI Issuers.

Public TLS uses cluster-wide ACME DNS-01 `ClusterIssuer`s (`letsencrypt-dns01-prod` /
`letsencrypt-dns01-staging`) backed by a VSO-synced Cloudflare DNS-01 API token.

Internal TLS and PostgreSQL mTLS avoid cluster-wide OpenBao PKI `ClusterIssuer`s.
`NamespacedOpenBaoIssuer` builds a namespace-scoped `Issuer`, ServiceAccount, and
single-SA TokenRequest Role bound to a matching OpenBao Kubernetes auth role and PKI
role; `CertIssuersStack` provisions that issuer for `grafana`, while `postgres` and
`marina` provision their own namespace-scoped issuers alongside their workloads.
"""

from dataclasses import dataclass
from typing import Any

import pulumi
import pulumi_kubernetes as k8s
from openbao import OPENBAO_ACTIVE_SERVICE_URL  # pyrefly: ignore[missing-import]
from substrate import (  # pyrefly: ignore[missing-import]
    CERT_MANAGER_NAMESPACE,
    GRAFANA_NAMESPACE,
    OPENBAO_NAMESPACE,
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
DEFAULT_VAULT_CONNECTION_REF = f"{OPENBAO_NAMESPACE}/default"

ACME_DEFAULT_EMAIL = "ops@openathena.ai"
LETSENCRYPT_PROD_SERVER = "https://acme-v02.api.letsencrypt.org/directory"
LETSENCRYPT_STAGING_SERVER = "https://acme-staging-v02.api.letsencrypt.org/directory"

LETSENCRYPT_DNS01_PROD_ISSUER = "letsencrypt-dns01-prod"
LETSENCRYPT_DNS01_STAGING_ISSUER = "letsencrypt-dns01-staging"

OPENBAO_POSTGRES_CLIENT_ISSUER = "openbao-postgres-client"
OPENBAO_IRIS_CONTROLLER_ISSUER = "openbao-iris-controller"

GRAFANA_PKI_SERVICE_ACCOUNT = "cert-manager-pg-client"
GRAFANA_PKI_VAULT_ROLE = "cert-manager-pg-grafana"
GRAFANA_PKI_SIGN_PATH = "pki_pg_client/sign/grafana"

IRIS_NAMESPACE = "iris"
IRIS_CONTROLLER_SERVICE_NAME = "iris-controller-svc"
IRIS_CONTROLLER_SERVICE_ACCOUNT = "iris-controller"
IRIS_PKI_SERVICE_ACCOUNT = "cert-manager-iris-tls"
IRIS_PKI_VAULT_ROLE = "cert-manager-iris-controller"
IRIS_PKI_SIGN_PATH = "pki_int/sign/iris-controller"
IRIS_CONTROLLER_TLS_SECRET = "iris-controller-tls"
IRIS_INTERNAL_CA_SECRET = "iris-internal-ca"
IRIS_INTERNAL_CA_VAULT_AUTH = "iris-internal-ca-auth"
IRIS_INTERNAL_CA_VAULT_PATH = "shared/internal-ca"
IRIS_SPOKE_PRIMARY_VAULT_ROLE = "iris-spoke-cw-us-east-02a"

OPENBAO_K8S_AUTH_MOUNT_PATH = "/v1/auth/kubernetes"
OPENBAO_VAULT_AUDIENCE = "vault"


@dataclass(frozen=True)
class CertIssuersStackArgs:
    """Arguments for deploying ACME DNS-01 ClusterIssuers and namespace-scoped OpenBao PKI Issuers.

    On a fresh cluster, `infra/pulumi`'s `IrisRbac` must create namespace `iris` and
    ServiceAccount `iris-controller` before `CertIssuersStack` provisions Iris's
    controller TLS issuer, certificate, and VSO CA sync (or supply `iris_namespace_dependency`).
    """

    acme_email: str = ACME_DEFAULT_EMAIL
    openbao_server: str = OPENBAO_ACTIVE_SERVICE_URL
    vso_dependency: pulumi.Resource | None = None
    grafana_namespace_dependency: pulumi.Resource | None = None
    iris_namespace_dependency: pulumi.Resource | None = None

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


@dataclass(frozen=True)
class _CustomResourceManifest:
    api_version: str
    kind: str
    metadata: dict[str, Any]
    spec: dict[str, Any]


def _create_custom_resource(
    resource_name: str,
    manifest: _CustomResourceManifest,
    *,
    opts: pulumi.ResourceOptions,
) -> k8s.apiextensions.CustomResource:
    return k8s.apiextensions.CustomResource(
        resource_name,
        api_version=manifest.api_version,
        kind=manifest.kind,
        metadata=manifest.metadata,
        spec=manifest.spec,
        opts=opts,
    )


def _dns01_vault_auth_manifest() -> _CustomResourceManifest:
    return _CustomResourceManifest(
        api_version="secrets.hashicorp.com/v1beta1",
        kind="VaultAuth",
        metadata={
            "name": CERT_MANAGER_DNS01_VAULT_AUTH,
            "namespace": CERT_MANAGER_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        spec={
            "vaultConnectionRef": DEFAULT_VAULT_CONNECTION_REF,
            "method": "kubernetes",
            "mount": "kubernetes",
            "kubernetes": {
                "role": CERT_MANAGER_DNS01_VAULT_ROLE,
                "serviceAccount": CERT_MANAGER_DNS01_SA,
                "audiences": [OPENBAO_VAULT_AUDIENCE],
            },
        },
    )


def _cloudflare_dns01_secret_manifest() -> _CustomResourceManifest:
    return _CustomResourceManifest(
        api_version="secrets.hashicorp.com/v1beta1",
        kind="VaultStaticSecret",
        metadata={
            "name": CLOUDFLARE_DNS01_SECRET_NAME,
            "namespace": CERT_MANAGER_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        spec={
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
    )


def _acme_dns01_cluster_issuer_manifest(
    *,
    name: str,
    server: str,
    email: str = ACME_DEFAULT_EMAIL,
    secret_name: str = CLOUDFLARE_DNS01_SECRET_NAME,
    secret_key: str = CLOUDFLARE_DNS01_SECRET_KEY,
) -> _CustomResourceManifest:
    return _CustomResourceManifest(
        api_version="cert-manager.io/v1",
        kind="ClusterIssuer",
        metadata={
            "name": name,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        spec={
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
    )


def _namespaced_vault_pki_issuer_manifest(
    spec: NamespacedOpenBaoIssuerSpec,
    *,
    server: str = OPENBAO_ACTIVE_SERVICE_URL,
) -> _CustomResourceManifest:
    """Build a namespace-scoped OpenBao PKI `Issuer` authenticated via Kubernetes TokenRequest."""
    return _CustomResourceManifest(
        api_version="cert-manager.io/v1",
        kind="Issuer",
        metadata={
            "name": spec.issuer_name,
            "namespace": spec.namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        spec={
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
    )


def _iris_controller_certificate_manifest() -> _CustomResourceManifest:
    dns_name = f"{IRIS_CONTROLLER_SERVICE_NAME}.{IRIS_NAMESPACE}.svc.cluster.local"
    return _CustomResourceManifest(
        api_version="cert-manager.io/v1",
        kind="Certificate",
        metadata={
            "name": IRIS_CONTROLLER_TLS_SECRET,
            "namespace": IRIS_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        spec={
            "secretName": IRIS_CONTROLLER_TLS_SECRET,
            "duration": "72h",
            "renewBefore": "24h",
            "commonName": dns_name,
            "dnsNames": [dns_name],
            "usages": ["server auth"],
            "issuerRef": {
                "name": OPENBAO_IRIS_CONTROLLER_ISSUER,
                "kind": "Issuer",
            },
        },
    )


def _iris_internal_ca_vault_auth_manifest() -> _CustomResourceManifest:
    return _CustomResourceManifest(
        api_version="secrets.hashicorp.com/v1beta1",
        kind="VaultAuth",
        metadata={
            "name": IRIS_INTERNAL_CA_VAULT_AUTH,
            "namespace": IRIS_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        spec={
            "vaultConnectionRef": DEFAULT_VAULT_CONNECTION_REF,
            "method": "kubernetes",
            "mount": "kubernetes",
            "kubernetes": {
                "role": IRIS_SPOKE_PRIMARY_VAULT_ROLE,
                "serviceAccount": IRIS_CONTROLLER_SERVICE_ACCOUNT,
                "audiences": [OPENBAO_VAULT_AUDIENCE],
            },
        },
    )


def _iris_internal_ca_secret_manifest() -> _CustomResourceManifest:
    return _CustomResourceManifest(
        api_version="secrets.hashicorp.com/v1beta1",
        kind="VaultStaticSecret",
        metadata={
            "name": IRIS_INTERNAL_CA_SECRET,
            "namespace": IRIS_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        spec={
            "vaultAuthRef": IRIS_INTERNAL_CA_VAULT_AUTH,
            "mount": "secret",
            "type": "kv-v2",
            "path": IRIS_INTERNAL_CA_VAULT_PATH,
            "refreshAfter": "1h",
            "destination": {
                "create": True,
                "name": IRIS_INTERNAL_CA_SECRET,
            },
        },
    )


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

        self.issuer = _create_custom_resource(
            f"{name}-issuer",
            _namespaced_vault_pki_issuer_manifest(spec, server=openbao_server),
            opts=child_opts(depends_on=[self.token_role_binding]),
        )

        self.register_outputs({"issuerName": f"{spec.namespace}/{spec.issuer_name}"})


class CertIssuersStack(pulumi.ComponentResource):
    """Cloudflare DNS-01 ACME ClusterIssuers and namespace-scoped OpenBao PKI Issuers (Grafana, Iris)."""

    def __init__(
        self,
        name: str,
        args: CertIssuersStackArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:control-plane:CertIssuersStack", name, None, opts)
        self._k8s_provider = k8s_provider

        self._configure_acme_dns01(args)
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
        self.iris_controller_issuer = NamespacedOpenBaoIssuer(
            "iris-controller-tls",
            NamespacedOpenBaoIssuerSpec(
                issuer_name=OPENBAO_IRIS_CONTROLLER_ISSUER,
                namespace=IRIS_NAMESPACE,
                service_account=IRIS_PKI_SERVICE_ACCOUNT,
                vault_role=IRIS_PKI_VAULT_ROLE,
                pki_sign_path=IRIS_PKI_SIGN_PATH,
            ),
            openbao_server=args.openbao_server,
            k8s_provider=k8s_provider,
            namespace_dependency=args.iris_namespace_dependency,
            opts=pulumi.ResourceOptions(parent=self),
        )
        self.iris_controller_certificate = _create_custom_resource(
            "certificate-iris-controller-tls",
            _iris_controller_certificate_manifest(),
            opts=self._child_opts(depends_on=[self.iris_controller_issuer]),
        )
        vso_deps = [dep for dep in (args.vso_dependency, args.iris_namespace_dependency) if dep is not None] or None
        self.iris_internal_ca_auth = _create_custom_resource(
            "iris-internal-ca-vault-auth",
            _iris_internal_ca_vault_auth_manifest(),
            opts=self._child_opts(depends_on=vso_deps),
        )
        self.iris_internal_ca_secret = _create_custom_resource(
            "vss-iris-internal-ca",
            _iris_internal_ca_secret_manifest(),
            opts=self._child_opts(depends_on=[self.iris_internal_ca_auth]),
        )

        self.cluster_issuer_names: tuple[str, ...] = (
            LETSENCRYPT_DNS01_PROD_ISSUER,
            LETSENCRYPT_DNS01_STAGING_ISSUER,
        )
        self.namespaced_issuer_names: tuple[str, ...] = (
            f"{GRAFANA_NAMESPACE}/{OPENBAO_POSTGRES_CLIENT_ISSUER}",
            f"{IRIS_NAMESPACE}/{OPENBAO_IRIS_CONTROLLER_ISSUER}",
        )
        self.register_outputs(
            {
                "certClusterIssuers": list(self.cluster_issuer_names),
                "certNamespacedIssuers": list(self.namespaced_issuer_names),
            }
        )

    def _child_opts(self, *, depends_on: list[pulumi.Resource] | None = None) -> pulumi.ResourceOptions:
        return pulumi.ResourceOptions(
            parent=self,
            provider=self._k8s_provider,
            depends_on=depends_on,
        )

    def _configure_acme_dns01(self, args: CertIssuersStackArgs) -> None:
        self.dns01_service_account = k8s.core.v1.ServiceAccount(
            "cert-manager-dns01-sa",
            metadata=k8s.meta.v1.ObjectMetaArgs(
                name=CERT_MANAGER_DNS01_SA,
                namespace=CERT_MANAGER_NAMESPACE,
                labels={PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            ),
            automount_service_account_token=False,
            opts=self._child_opts(),
        )

        vso_deps: list[pulumi.Resource] = [self.dns01_service_account]
        if args.vso_dependency is not None:
            vso_deps.append(args.vso_dependency)

        self.dns01_vault_auth = _create_custom_resource(
            "cert-manager-dns01-vault-auth",
            _dns01_vault_auth_manifest(),
            opts=self._child_opts(depends_on=vso_deps),
        )

        self.cloudflare_dns01_secret = _create_custom_resource(
            "vss-cloudflare-dns01-api-token",
            _cloudflare_dns01_secret_manifest(),
            opts=self._child_opts(depends_on=[self.dns01_vault_auth]),
        )

        self.letsencrypt_dns01_prod = _create_custom_resource(
            "clusterissuer-letsencrypt-dns01-prod",
            _acme_dns01_cluster_issuer_manifest(
                name=LETSENCRYPT_DNS01_PROD_ISSUER,
                server=LETSENCRYPT_PROD_SERVER,
                email=args.acme_email,
            ),
            opts=self._child_opts(depends_on=[self.cloudflare_dns01_secret]),
        )

        self.letsencrypt_dns01_staging = _create_custom_resource(
            "clusterissuer-letsencrypt-dns01-staging",
            _acme_dns01_cluster_issuer_manifest(
                name=LETSENCRYPT_DNS01_STAGING_ISSUER,
                server=LETSENCRYPT_STAGING_SERVER,
                email=args.acme_email,
            ),
            opts=self._child_opts(depends_on=[self.cloudflare_dns01_secret]),
        )
