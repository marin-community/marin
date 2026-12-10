# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Declarative OpenBao policies, auth roles, CoreWeave WIF OIDC roles, and PKI roles.

Manages OpenBao configuration that Pulumi can safely preview, reconcile, and prune:
- Static and per-cluster ACL policies (`policies/*.hcl`).
- Primary-cluster Kubernetes auth roles (`auth/kubernetes/role/*`).
- Spoke CKS stateless OIDC JWT auth backends and roles (`auth/k8s-<cluster>/*`).
- GitHub Actions JWT auth backend and branch/environment roles (`auth/github/*`).
- Human OIDC login roles (`auth/oidc/role/{operator,human-s3}`; `auth/oidc/config`
  remains out-of-band so `oidc_client_secret` never enters Pulumi state).
- OpenBao Identity OIDC provider, signing key, and CoreWeave WIF roles.
- Short-lived PKI signing roles (`pki_pg_client/roles/*`).

Immutable Day-0 foundation state (base secret mounts, Root and Intermediate CA private
keys, and `auth/oidc/config`) stays out of Pulumi in
`infra/control-plane/openbao/bootstrap.sh`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pulumi
import pulumi_vault as vault

POLICIES_DIR = Path(__file__).resolve().parent / "policies"

PRIMARY_CLUSTER = "cw-us-east-02a"
OPENBAO_PUBLIC_URL = "https://openbao.oa.dev"
GITHUB_OIDC_ISSUER = "https://token.actions.githubusercontent.com"
MARIN_GITHUB_REPO = "marin-community/marin"

K8S_AUTH_BACKEND = "kubernetes"
OIDC_AUTH_BACKEND = "oidc"
GITHUB_AUTH_BACKEND = "github"
PKI_SERVER_INT_BACKEND = "pki_int"
PKI_PG_CLIENT_BACKEND = "pki_pg_client"

OPERATOR_ADMIN_POLICY = "operator-admin"
CW_HUMAN_S3_POLICY = "cw-human-s3"
IRIS_CI_NAMESPACE = "iris-ci"
CERT_MANAGER_IRIS_CONTROLLER_POLICY = "cert-manager-iris-controller"
CERT_MANAGER_IRIS_CI_CONTROLLER_POLICY = "cert-manager-iris-ci-controller"
BOUND_CLAIMS_TYPE_STRING = "string"
BOUND_CLAIMS_TYPE_GLOB = "glob"
DEFAULT_HUMAN_EMAIL_DOMAIN = "openathena.ai"

WORKLOAD_TOKEN_TTL = 1800
WORKLOAD_TOKEN_MAX_TTL = 3600
CI_TOKEN_TTL = 900
CI_TOKEN_MAX_TTL = 1800
HUMAN_TOKEN_TTL = 14400
HUMAN_TOKEN_MAX_TTL = 28800
CW_OIDC_KEY_NAME = "coreweave"
CW_OIDC_ROTATION_SECONDS = 86400
CW_OIDC_ROLE_TTL = 3600
PKI_LEAF_TTL = "259200"
PKI_LEAF_MAX_TTL = "604800"

OIDC_LOCAL_CALLBACK_URI = "http://localhost:8250/oidc/callback"
OIDC_SCOPES: tuple[str, ...] = ("openid", "email", "profile")


@dataclass(frozen=True)
class K8sAuthRoleSpec:
    """One primary-cluster Kubernetes auth role bound to a single (namespace, SA) pair."""

    role_name: str
    namespace: str
    service_account: str
    policy: str
    token_ttl: int = WORKLOAD_TOKEN_TTL
    token_max_ttl: int = WORKLOAD_TOKEN_MAX_TTL

    def __post_init__(self) -> None:
        if not self.namespace or "*" in self.namespace:
            raise ValueError(f"K8sAuthRoleSpec.namespace must be a concrete namespace, got {self.namespace!r}")
        if not self.service_account or "*" in self.service_account:
            raise ValueError(
                f"K8sAuthRoleSpec.service_account must be a concrete service account, got {self.service_account!r}"
            )


@dataclass(frozen=True)
class SpokeClusterSpec:
    """One remote CoreWeave CKS spoke authenticating statelessly via CKS OIDC JWT."""

    name: str
    oidc_issuer: str
    iris_namespace: str = "iris"
    enable_finelog: bool = True

    @property
    def auth_path(self) -> str:
        return f"k8s-{self.name}"


@dataclass(frozen=True)
class GitHubRoleSpec:
    """One GitHub Actions JWT role strictly pinned to `marin-community/marin`."""

    role_name: str
    bound_claims: tuple[tuple[str, str], ...]
    policy: str = "ci-main"
    token_ttl: int = CI_TOKEN_TTL
    token_max_ttl: int = CI_TOKEN_MAX_TTL


@dataclass(frozen=True)
class CwOidcRoleSpec:
    """One OpenBao Identity OIDC role for CoreWeave Object Storage WIF."""

    name: str
    client_id: str
    template: str
    ttl: int = CW_OIDC_ROLE_TTL


@dataclass(frozen=True)
class PgClientPkiRoleSpec:
    """One per-namespace PostgreSQL mTLS client PKI role on `pki_pg_client/`."""

    name: str
    allowed_cns: tuple[str, ...]
    ttl: str = PKI_LEAF_TTL
    max_ttl: str = PKI_LEAF_MAX_TTL

    def __post_init__(self) -> None:
        if not self.allowed_cns or any(not cn or "*" in cn for cn in self.allowed_cns):
            raise ValueError(f"PgClientPkiRoleSpec.allowed_cns must list concrete CNs, got {self.allowed_cns!r}")


@dataclass(frozen=True)
class ServerPkiRoleSpec:
    """One server-only internal TLS PKI role on `pki_int/`."""

    name: str
    allowed_domains: tuple[str, ...]
    ttl: str = PKI_LEAF_TTL
    max_ttl: str = PKI_LEAF_MAX_TTL

    def __post_init__(self) -> None:
        if not self.allowed_domains or any(not domain or "*" in domain for domain in self.allowed_domains):
            raise ValueError(
                f"ServerPkiRoleSpec.allowed_domains must list concrete DNS names, got {self.allowed_domains!r}"
            )


@dataclass(frozen=True)
class _CwWifOidcResources:
    identity_oidc: vault.identity.Oidc
    signing_key: vault.identity.OidcKey
    roles: dict[str, vault.identity.OidcRole]


STATIC_POLICY_NAMES: tuple[str, ...] = (
    OPERATOR_ADMIN_POLICY,
    "iris-hub",
    "finelog-hub",
    "grafana",
    "cert-manager-dns01",
    "cert-manager-pg-grafana",
    CERT_MANAGER_IRIS_CONTROLLER_POLICY,
    CERT_MANAGER_IRIS_CI_CONTROLLER_POLICY,
    "ci-main",
    "snapshot-backup",
    CW_HUMAN_S3_POLICY,
)

STATIC_PRIMARY_K8S_ROLES: tuple[K8sAuthRoleSpec, ...] = (
    K8sAuthRoleSpec("snapshot-backup", "openbao", "openbao-backup", "snapshot-backup"),
    K8sAuthRoleSpec("iris-hub", "iris-hub", "iris-hub-controller", "iris-hub"),
    K8sAuthRoleSpec("finelog-hub", "finelog-hub", "finelog-hub", "finelog-hub"),
    K8sAuthRoleSpec("grafana", "grafana", "grafana", "grafana"),
    K8sAuthRoleSpec("cert-manager-dns01", "cert-manager", "cert-manager-dns01", "cert-manager-dns01"),
    K8sAuthRoleSpec("cert-manager-pg-grafana", "grafana", "cert-manager-pg-client", "cert-manager-pg-grafana"),
    K8sAuthRoleSpec(
        CERT_MANAGER_IRIS_CONTROLLER_POLICY,
        "iris",
        "cert-manager-iris-tls",
        CERT_MANAGER_IRIS_CONTROLLER_POLICY,
    ),
)

GITHUB_ACTIONS_ROLES: tuple[GitHubRoleSpec, ...] = (
    GitHubRoleSpec(
        role_name="ci-main",
        bound_claims=(("repository", MARIN_GITHUB_REPO), ("ref", "refs/heads/main")),
    ),
    GitHubRoleSpec(
        role_name="ci-production",
        bound_claims=(("repository", MARIN_GITHUB_REPO), ("environment", "production")),
    ),
)

CW_OIDC_ROLES: tuple[CwOidcRoleSpec, ...] = (
    CwOidcRoleSpec("cw-human", "cwobject-human", '{"role":"human","entity":{{identity.entity.name}}}'),
    CwOidcRoleSpec("cw-finelog-hub", "cwobject-finelog-hub", '{"service":"finelog-hub","cw_role":"cw-finelog-hub"}'),
    CwOidcRoleSpec(
        "cw-finelog-spoke",
        "cwobject-finelog-spoke",
        '{"service":"finelog-spoke","cw_role":"cw-finelog-spoke"}',
    ),
    CwOidcRoleSpec("cw-iris-hub", "cwobject-iris-hub", '{"service":"iris-hub","cw_role":"cw-iris-hub"}'),
    CwOidcRoleSpec("cw-iris-spoke", "cwobject-iris-spoke", '{"service":"iris-spoke","cw_role":"cw-iris-spoke"}'),
    CwOidcRoleSpec(
        "cw-openbao-backup",
        "cwobject-openbao-backup",
        '{"service":"openbao-backup","cw_role":"cw-openbao-backup"}',
    ),
    CwOidcRoleSpec("cw-task-user", "cwobject-task-user", '{"service":"task-user","cw_role":"cw-task-user"}'),
)

PG_CLIENT_PKI_ROLES: tuple[PgClientPkiRoleSpec, ...] = (PgClientPkiRoleSpec("grafana", ("grafana",)),)

# Separate prod and CI server PKI roles so a compromised CI spoke cannot sign
# certificates for production `iris-controller-svc.iris.svc.cluster.local`.
SERVER_PKI_ROLES: tuple[ServerPkiRoleSpec, ...] = (
    ServerPkiRoleSpec("iris-controller", ("iris-controller-svc.iris.svc.cluster.local",)),
    ServerPkiRoleSpec("iris-ci-controller", ("iris-ci-controller-svc.iris-ci.svc.cluster.local",)),
)


@dataclass(frozen=True)
class OpenBaoConfigStackArgs:
    """Typed stack inputs for `marin-openbao-config`."""

    openbao_public_url: str
    operator_emails: tuple[str, ...]
    spokes: tuple[SpokeClusterSpec, ...]
    primary_cluster: str = PRIMARY_CLUSTER
    human_allowed_email_domain: str = DEFAULT_HUMAN_EMAIL_DOMAIN

    def __post_init__(self) -> None:
        if not self.openbao_public_url.startswith("https://"):
            raise ValueError(f"openbao_public_url must use https://, got {self.openbao_public_url!r}")
        if not self.operator_emails:
            raise ValueError("operator_emails must contain at least one explicit operator email")
        if not self.human_allowed_email_domain or "*" in self.human_allowed_email_domain:
            raise ValueError(
                f"human_allowed_email_domain must be a concrete domain, got {self.human_allowed_email_domain!r}"
            )


def read_static_policy(name: str, *, policies_dir: Path = POLICIES_DIR) -> str:
    return (policies_dir / f"{name}.hcl").read_text(encoding="utf-8")


def render_spoke_policy(template_name: str, cluster: str, *, policies_dir: Path = POLICIES_DIR) -> str:
    """Render a per-cluster spoke HCL policy template (`{{cluster}}` -> `cluster`)."""
    template = (policies_dir / f"{template_name}.hcl").read_text(encoding="utf-8")
    return template.replace("{{cluster}}", cluster)


def build_primary_k8s_roles(primary_cluster: str) -> tuple[K8sAuthRoleSpec, ...]:
    """Return all primary-cluster Kubernetes auth role specs including co-located spoke controllers."""
    return (
        *STATIC_PRIMARY_K8S_ROLES,
        K8sAuthRoleSpec(
            f"iris-spoke-{primary_cluster}",
            "iris",
            "iris-controller",
            f"iris-spoke-{primary_cluster}",
        ),
        K8sAuthRoleSpec(
            f"finelog-spoke-{primary_cluster}",
            "iris",
            "finelog",
            f"finelog-spoke-{primary_cluster}",
        ),
    )


def build_pg_client_pki_role_args(spec: PgClientPkiRoleSpec) -> vault.pkisecret.SecretBackendRoleArgs:
    """Build typed `vault.pkisecret.SecretBackendRoleArgs` for a PostgreSQL mTLS client role."""
    return vault.pkisecret.SecretBackendRoleArgs(
        backend=PKI_PG_CLIENT_BACKEND,
        name=spec.name,
        allowed_domains=list(spec.allowed_cns),
        allow_bare_domains=True,
        allow_subdomains=False,
        allow_glob_domains=False,
        allow_ip_sans=False,
        allow_localhost=False,
        enforce_hostnames=False,
        server_flag=False,
        client_flag=True,
        ext_key_usages=["ClientAuth"],
        key_type="any",
        key_bits=0,
        no_store=True,
        ttl=spec.ttl,
        max_ttl=spec.max_ttl,
    )


def build_server_pki_role_args(spec: ServerPkiRoleSpec) -> vault.pkisecret.SecretBackendRoleArgs:
    """Build typed `vault.pkisecret.SecretBackendRoleArgs` for a server-only internal TLS role."""
    return vault.pkisecret.SecretBackendRoleArgs(
        backend=PKI_SERVER_INT_BACKEND,
        name=spec.name,
        allowed_domains=list(spec.allowed_domains),
        allow_bare_domains=True,
        allow_subdomains=False,
        allow_glob_domains=False,
        allow_ip_sans=False,
        allow_localhost=False,
        server_flag=True,
        client_flag=False,
        ext_key_usages=["ServerAuth"],
        key_type="any",
        key_bits=0,
        no_store=True,
        ttl=spec.ttl,
        max_ttl=spec.max_ttl,
    )


class OpenBaoConfigStack(pulumi.ComponentResource):
    """Declarative OpenBao policies, auth methods/roles, Identity OIDC WIF, and PKI signing roles."""

    def __init__(
        self,
        name: str,
        args: OpenBaoConfigStackArgs,
        *,
        vault_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:openbao:ConfigStack", name, None, opts)
        self._provider = vault_provider

        self.policies = self._create_policies(args)
        self.primary_k8s_roles = self._create_primary_k8s_roles(args.primary_cluster)
        self.spoke_auth_backends, self.spoke_jwt_roles = self._create_spoke_jwt_auth(args)
        self.github_auth_backend, self.github_roles = self._create_github_auth(args)
        self.human_oidc_roles = self._create_human_oidc_roles(args)
        cw_wif = self._create_cw_wif_oidc(args)
        self.identity_oidc = cw_wif.identity_oidc
        self.cw_oidc_key = cw_wif.signing_key
        self.cw_oidc_roles = cw_wif.roles
        self.pki_roles = self._create_pki_roles()

        self.register_outputs(
            {
                "policies": sorted(self.policies.keys()),
                "primaryK8sRoles": sorted(self.primary_k8s_roles.keys()),
                "spokeAuthPaths": sorted(self.spoke_auth_backends.keys()),
                "cwOidcRoles": sorted(self.cw_oidc_roles.keys()),
                "pkiRoles": sorted(self.pki_roles.keys()),
            }
        )

    def _child_opts(self, *, depends_on: list[pulumi.Resource] | None = None) -> pulumi.ResourceOptions:
        return pulumi.ResourceOptions(
            parent=self,
            provider=self._provider,
            depends_on=depends_on,
        )

    def _create_policies(self, args: OpenBaoConfigStackArgs) -> dict[str, vault.Policy]:
        created: dict[str, vault.Policy] = {}
        for policy_name in STATIC_POLICY_NAMES:
            created[policy_name] = vault.Policy(
                f"policy-{policy_name}",
                name=policy_name,
                policy=read_static_policy(policy_name),
                opts=self._child_opts(),
            )

        for template_name in ("iris-spoke", "finelog-spoke"):
            policy_name = f"{template_name}-{args.primary_cluster}"
            created[policy_name] = vault.Policy(
                f"policy-{policy_name}",
                name=policy_name,
                policy=render_spoke_policy(template_name, args.primary_cluster),
                opts=self._child_opts(),
            )

        for spoke in args.spokes:
            templates = ("iris-spoke", "finelog-spoke") if spoke.enable_finelog else ("iris-spoke",)
            for template_name in templates:
                policy_name = f"{template_name}-{spoke.name}"
                created[policy_name] = vault.Policy(
                    f"policy-{policy_name}",
                    name=policy_name,
                    policy=render_spoke_policy(template_name, spoke.name),
                    opts=self._child_opts(),
                )
        return created

    def _create_primary_k8s_roles(self, primary_cluster: str) -> dict[str, vault.kubernetes.AuthBackendRole]:
        created: dict[str, vault.kubernetes.AuthBackendRole] = {}
        for spec in build_primary_k8s_roles(primary_cluster):
            created[spec.role_name] = vault.kubernetes.AuthBackendRole(
                f"k8s-role-{spec.role_name}",
                backend=K8S_AUTH_BACKEND,
                role_name=spec.role_name,
                bound_service_account_names=[spec.service_account],
                bound_service_account_namespaces=[spec.namespace],
                token_policies=[spec.policy],
                token_ttl=spec.token_ttl,
                token_max_ttl=spec.token_max_ttl,
                opts=self._child_opts(depends_on=[self.policies[spec.policy]]),
            )
        return created

    def _create_spoke_jwt_auth(
        self,
        args: OpenBaoConfigStackArgs,
    ) -> tuple[dict[str, vault.jwt.AuthBackend], dict[str, vault.jwt.AuthBackendRole]]:
        backends: dict[str, vault.jwt.AuthBackend] = {}
        roles: dict[str, vault.jwt.AuthBackendRole] = {}
        for spoke in args.spokes:
            backend = vault.jwt.AuthBackend(
                f"jwt-backend-{spoke.auth_path}",
                path=spoke.auth_path,
                type="jwt",
                oidc_discovery_url=spoke.oidc_issuer,
                bound_issuer=spoke.oidc_issuer,
                opts=self._child_opts(),
            )
            backends[spoke.auth_path] = backend

            pki_policy = (
                CERT_MANAGER_IRIS_CI_CONTROLLER_POLICY
                if spoke.iris_namespace == IRIS_CI_NAMESPACE
                else CERT_MANAGER_IRIS_CONTROLLER_POLICY
            )
            # Keep the existing logical resource names for iris-spoke-* and finelog-spoke-*
            # so Pulumi updates existing state in place without delete/recreate churn.
            spoke_role_specs: list[tuple[str, str, str, str, str, str]] = [
                (
                    f"jwt-role-iris-spoke-{spoke.name}",
                    f"iris-spoke-{spoke.name}",
                    f"iris-spoke-{spoke.name}",
                    spoke.iris_namespace,
                    "iris-controller",
                    f"iris-spoke-{spoke.name}",
                ),
                (
                    f"jwt-role-{spoke.name}-{pki_policy}",
                    f"{spoke.name}/{pki_policy}",
                    pki_policy,
                    spoke.iris_namespace,
                    "cert-manager-iris-tls",
                    pki_policy,
                ),
            ]
            if spoke.enable_finelog:
                spoke_role_specs.append(
                    (
                        f"jwt-role-finelog-spoke-{spoke.name}",
                        f"finelog-spoke-{spoke.name}",
                        f"finelog-spoke-{spoke.name}",
                        "iris",
                        "finelog",
                        f"finelog-spoke-{spoke.name}",
                    )
                )

            for resource_name, key, role_name, namespace, service_account, policy_name in spoke_role_specs:
                roles[key] = vault.jwt.AuthBackendRole(
                    resource_name,
                    backend=backend.path,
                    role_name=role_name,
                    role_type="jwt",
                    user_claim="sub",
                    bound_audiences=["vault"],
                    bound_subject=f"system:serviceaccount:{namespace}:{service_account}",
                    token_policies=[policy_name],
                    token_ttl=WORKLOAD_TOKEN_TTL,
                    token_max_ttl=WORKLOAD_TOKEN_MAX_TTL,
                    opts=self._child_opts(depends_on=[backend, self.policies[policy_name]]),
                )
        return backends, roles

    def _create_github_auth(
        self,
        args: OpenBaoConfigStackArgs,
    ) -> tuple[vault.jwt.AuthBackend, dict[str, vault.jwt.AuthBackendRole]]:
        backend = vault.jwt.AuthBackend(
            "jwt-backend-github",
            path=GITHUB_AUTH_BACKEND,
            type="jwt",
            oidc_discovery_url=GITHUB_OIDC_ISSUER,
            bound_issuer=GITHUB_OIDC_ISSUER,
            opts=self._child_opts(),
        )
        roles: dict[str, vault.jwt.AuthBackendRole] = {}
        for spec in GITHUB_ACTIONS_ROLES:
            roles[spec.role_name] = vault.jwt.AuthBackendRole(
                f"github-role-{spec.role_name}",
                backend=backend.path,
                role_name=spec.role_name,
                role_type="jwt",
                user_claim="actor",
                bound_audiences=[args.openbao_public_url],
                bound_claims_type=BOUND_CLAIMS_TYPE_STRING,
                bound_claims=dict(spec.bound_claims),
                token_policies=[spec.policy],
                token_ttl=spec.token_ttl,
                token_max_ttl=spec.token_max_ttl,
                opts=self._child_opts(depends_on=[backend, self.policies[spec.policy]]),
            )
        return backend, roles

    def _create_human_oidc_roles(self, args: OpenBaoConfigStackArgs) -> dict[str, vault.jwt.AuthBackendRole]:
        redirect_uris = [
            f"{args.openbao_public_url}/ui/vault/auth/oidc/oidc/callback",
            OIDC_LOCAL_CALLBACK_URI,
        ]
        operator_role = vault.jwt.AuthBackendRole(
            "oidc-role-operator",
            backend=OIDC_AUTH_BACKEND,
            role_name="operator",
            role_type="oidc",
            user_claim="email",
            allowed_redirect_uris=redirect_uris,
            oidc_scopes=list(OIDC_SCOPES),
            bound_claims_type=BOUND_CLAIMS_TYPE_STRING,
            # pulumi-vault encodes multi-value string claims as comma-separated entries.
            bound_claims={"email": ",".join(args.operator_emails)},
            token_policies=[OPERATOR_ADMIN_POLICY, CW_HUMAN_S3_POLICY],
            token_ttl=HUMAN_TOKEN_TTL,
            token_max_ttl=HUMAN_TOKEN_MAX_TTL,
            opts=self._child_opts(depends_on=[self.policies[OPERATOR_ADMIN_POLICY], self.policies[CW_HUMAN_S3_POLICY]]),
        )
        human_s3_role = vault.jwt.AuthBackendRole(
            "oidc-role-human-s3",
            backend=OIDC_AUTH_BACKEND,
            role_name="human-s3",
            role_type="oidc",
            user_claim="email",
            allowed_redirect_uris=redirect_uris,
            oidc_scopes=list(OIDC_SCOPES),
            bound_claims_type=BOUND_CLAIMS_TYPE_GLOB,
            bound_claims={"email": f"*@{args.human_allowed_email_domain}"},
            token_policies=[CW_HUMAN_S3_POLICY],
            token_ttl=HUMAN_TOKEN_TTL,
            token_max_ttl=HUMAN_TOKEN_MAX_TTL,
            opts=self._child_opts(depends_on=[self.policies[CW_HUMAN_S3_POLICY]]),
        )
        return {"operator": operator_role, "human-s3": human_s3_role}

    def _create_cw_wif_oidc(self, args: OpenBaoConfigStackArgs) -> _CwWifOidcResources:
        identity_oidc = vault.identity.Oidc(
            "identity-oidc-config",
            issuer=args.openbao_public_url,
            opts=self._child_opts(),
        )
        cw_key = vault.identity.OidcKey(
            f"identity-oidc-key-{CW_OIDC_KEY_NAME}",
            name=CW_OIDC_KEY_NAME,
            algorithm="RS256",
            rotation_period=CW_OIDC_ROTATION_SECONDS,
            verification_ttl=CW_OIDC_ROTATION_SECONDS,
            allowed_client_ids=["*"],
            opts=self._child_opts(depends_on=[identity_oidc]),
        )
        roles: dict[str, vault.identity.OidcRole] = {}
        for spec in CW_OIDC_ROLES:
            roles[spec.name] = vault.identity.OidcRole(
                f"identity-oidc-role-{spec.name}",
                name=spec.name,
                key=cw_key.name,
                client_id=spec.client_id,
                template=spec.template,
                ttl=spec.ttl,
                opts=self._child_opts(depends_on=[cw_key]),
            )
        return _CwWifOidcResources(identity_oidc=identity_oidc, signing_key=cw_key, roles=roles)

    def _create_pki_roles(self) -> dict[str, vault.pkisecret.SecretBackendRole]:
        created: dict[str, vault.pkisecret.SecretBackendRole] = {}
        for pg_spec in PG_CLIENT_PKI_ROLES:
            role_key = f"{PKI_PG_CLIENT_BACKEND}/{pg_spec.name}"
            created[role_key] = vault.pkisecret.SecretBackendRole(
                f"pki-pg-client-role-{pg_spec.name}",
                args=build_pg_client_pki_role_args(pg_spec),
                opts=self._child_opts(),
            )
        for server_spec in SERVER_PKI_ROLES:
            role_key = f"{PKI_SERVER_INT_BACKEND}/{server_spec.name}"
            created[role_key] = vault.pkisecret.SecretBackendRole(
                f"pki-server-role-{server_spec.name}",
                args=build_server_pki_role_args(server_spec),
                opts=self._child_opts(),
            )
        return created


def parse_spokes_config(raw_spokes: list[dict[str, Any]]) -> tuple[SpokeClusterSpec, ...]:
    """Validate and convert stack YAML `spokes` entries into typed `SpokeClusterSpec` values."""
    parsed: list[SpokeClusterSpec] = []
    for entry in raw_spokes:
        name = entry.get("name")
        oidc_issuer = entry.get("oidcIssuer")
        iris_namespace = entry.get("irisNamespace", "iris")
        enable_finelog = entry.get("enableFinelog", True)
        if not isinstance(name, str) or not name:
            raise ValueError(f"spoke entry requires a non-empty string 'name', got {name!r}")
        if not isinstance(oidc_issuer, str) or not oidc_issuer.startswith("https://"):
            raise ValueError(f"spoke {name!r} requires an https:// 'oidcIssuer', got {oidc_issuer!r}")
        if not isinstance(iris_namespace, str) or not iris_namespace:
            raise ValueError(f"spoke {name!r} requires a non-empty string 'irisNamespace', got {iris_namespace!r}")
        if not isinstance(enable_finelog, bool):
            raise ValueError(f"spoke {name!r} 'enableFinelog' must be a bool, got {enable_finelog!r}")
        parsed.append(
            SpokeClusterSpec(
                name=name,
                oidc_issuer=oidc_issuer,
                iris_namespace=iris_namespace,
                enable_finelog=enable_finelog,
            )
        )
    return tuple(parsed)
