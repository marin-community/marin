# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Declarative OpenBao policies, auth roles, CoreWeave WIF OIDC roles, and PKI roles.

Manages OpenBao configuration that Pulumi can safely preview, reconcile, and prune:
- Static and per-cluster ACL policies (`policies/*.hcl`).
- Primary-cluster Kubernetes auth roles (`auth/kubernetes/role/*`).
- Spoke CKS stateless OIDC JWT auth backends and roles (`auth/k8s-<cluster>/*`).
- Per-cluster Iris workload-identity EdDSA JWT auth backends, entity-templated
  task policies, and short-lived task roles (`auth/iris-jwt-<cluster>/*`).
- Human OIDC login roles (`auth/oidc/role/{operator,human-s3}`; `auth/oidc/config`
  remains out-of-band so `oidc_client_secret` never enters Pulumi state).
- OpenBao Identity OIDC provider, signing key, and CoreWeave WIF roles.
- Short-lived PKI signing roles (`pki_int/roles/*` and `pki_pg_client/roles/*`).

Immutable Day-0 foundation state (base secret mounts, Root and Intermediate CA private
keys, and `auth/oidc/config`) stays out of Pulumi in
`infra/control-plane/openbao/bootstrap.sh`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pulumi
import pulumi_vault as vault
from rigging.openbao import (
    DEFAULT_OPENBAO_HUMAN_ROLE,
    IRIS_JWT_GROUPS_CLAIM,
    IRIS_TASK_OPENBAO_ROLE,
    OPENBAO_AUDIENCE,
    OPENBAO_TASK_JWT_TTL_SECONDS,
    TASK_SECRETS_ROLE,
    iris_jwt_auth_path,
)

POLICIES_DIR = Path(__file__).resolve().parent / "policies"

PRIMARY_CLUSTER = "cw-us-east-02a"
OPENBAO_PUBLIC_URL = "https://openbao.oa.dev"

K8S_AUTH_BACKEND = "kubernetes"
OIDC_AUTH_BACKEND = "oidc"
PKI_INT_BACKEND = "pki_int"
PKI_PG_CLIENT_BACKEND = "pki_pg_client"

OPERATOR_ADMIN_POLICY = "operator-admin"
CW_HUMAN_S3_POLICY = "cw-human-s3"
USER_SELF_POLICY = "user-self"
TASK_TEAM_RESEARCH_POLICY = "task-team-research"
TASK_TEAM_SMOKE_POLICY = "task-team-smoke"
IRIS_TASK_USER_POLICY_TEMPLATE = "iris-task-user"
IRIS_SMOKE_TASK_USER_POLICY_TEMPLATE = "iris-task-user-smoke"
IRIS_JWT_TASK_ROLE = IRIS_TASK_OPENBAO_ROLE
IRIS_TASK_TEAM_GROUPS: tuple[tuple[str, str], ...] = (("research", TASK_TEAM_RESEARCH_POLICY),)
IRIS_SMOKE_TASK_TEAM_GROUPS: tuple[tuple[str, str], ...] = (("smoke", TASK_TEAM_SMOKE_POLICY),)
IRIS_TASK_TOKEN_TTL = OPENBAO_TASK_JWT_TTL_SECONDS
IRIS_TASK_TOKEN_MAX_TTL = OPENBAO_TASK_JWT_TTL_SECONDS
IRIS_TASK_TOKEN_TYPE = "service"
IRIS_TASK_JWT_AUDIENCE = OPENBAO_AUDIENCE
IRIS_TASK_JWT_ROLE_CLAIM = TASK_SECRETS_ROLE
IRIS_JWT_SUPPORTED_ALGS: tuple[str, ...] = ("EdDSA",)
BOUND_CLAIMS_TYPE_STRING = "string"
BOUND_CLAIMS_TYPE_GLOB = "glob"
DEFAULT_HUMAN_EMAIL_DOMAIN = "openathena.ai"

WORKLOAD_TOKEN_TTL = 1800
WORKLOAD_TOKEN_MAX_TTL = 3600
HUMAN_TOKEN_TTL = 14400
HUMAN_TOKEN_MAX_TTL = 28800
CW_OIDC_KEY_NAME = "coreweave"
CW_OIDC_ROTATION_SECONDS = 86400
CW_OIDC_ROLE_TTL = 3600
PKI_LEAF_TTL = "259200"
PKI_LEAF_MAX_TTL = "604800"

OIDC_LOCAL_CALLBACK_URI = "http://localhost:8250/oidc/callback"
OIDC_LOCAL_UI_CALLBACK_URIS: tuple[str, ...] = (
    "http://127.0.0.1:8200/ui/vault/auth/oidc/oidc/callback",
    "http://localhost:8200/ui/vault/auth/oidc/oidc/callback",
)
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
class SmokeClusterSpec:
    """One isolated smoke/CI Iris cluster limited to smoke-scoped task secrets."""

    name: str

    def __post_init__(self) -> None:
        iris_jwt_auth_path(self.name)


@dataclass(frozen=True)
class _IrisJwtClusterMountSpec:
    cluster: str
    user_policy_name: str
    user_policy_template: str
    team_groups: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class CwOidcRoleSpec:
    """One OpenBao Identity OIDC role for CoreWeave Object Storage WIF."""

    name: str
    client_id: str
    template: str
    ttl: int = CW_OIDC_ROLE_TTL


@dataclass(frozen=True)
class ServerPkiRoleSpec:
    """One internal TLS server PKI role on `pki_int/` (ServerAuth only, no IP/localhost SANs)."""

    name: str
    allowed_domains: tuple[str, ...]
    ttl: str = PKI_LEAF_TTL
    max_ttl: str = PKI_LEAF_MAX_TTL

    def __post_init__(self) -> None:
        if not self.allowed_domains or any(not domain or "*" in domain for domain in self.allowed_domains):
            raise ValueError(
                f"ServerPkiRoleSpec.allowed_domains must list concrete domains, got {self.allowed_domains!r}"
            )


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
class _CwWifOidcResources:
    identity_oidc: vault.identity.Oidc
    signing_key: vault.identity.OidcKey
    roles: dict[str, vault.identity.OidcRole]


@dataclass(frozen=True)
class _IrisJwtAuthResources:
    backends: dict[str, vault.jwt.AuthBackend]
    policies: dict[str, vault.Policy]
    roles: dict[str, vault.jwt.AuthBackendRole]
    groups: dict[str, vault.identity.Group]
    group_aliases: dict[str, vault.identity.GroupAlias]


STATIC_POLICY_NAMES: tuple[str, ...] = (
    OPERATOR_ADMIN_POLICY,
    "iris-hub",
    "finelog-hub",
    "grafana",
    "postgres",
    "marina",
    "marina-hourly",
    "marina-public-applets",
    "cert-manager-dns01",
    "cert-manager-pg-grafana",
    "cert-manager-pg-marina",
    "cert-manager-pg-postgres",
    "snapshot-backup",
    CW_HUMAN_S3_POLICY,
    TASK_TEAM_RESEARCH_POLICY,
    TASK_TEAM_SMOKE_POLICY,
)

STATIC_PRIMARY_K8S_ROLES: tuple[K8sAuthRoleSpec, ...] = (
    K8sAuthRoleSpec("snapshot-backup", "openbao", "openbao-backup", "snapshot-backup"),
    K8sAuthRoleSpec("iris-hub", "iris-hub", "iris-hub-controller", "iris-hub"),
    K8sAuthRoleSpec("finelog-hub", "finelog-hub", "finelog-hub", "finelog-hub"),
    K8sAuthRoleSpec("grafana", "grafana", "grafana", "grafana"),
    K8sAuthRoleSpec("postgres", "postgres", "postgres", "postgres"),
    K8sAuthRoleSpec("marina", "marina", "marina", "marina"),
    K8sAuthRoleSpec("marina-hourly", "marina", "marina-hourly", "marina-hourly"),
    K8sAuthRoleSpec("marina-public-applets", "marina", "marina-public-applets", "marina-public-applets"),
    K8sAuthRoleSpec("cert-manager-dns01", "cert-manager", "cert-manager-dns01", "cert-manager-dns01"),
    K8sAuthRoleSpec("cert-manager-pg-grafana", "grafana", "cert-manager-pg-client", "cert-manager-pg-grafana"),
    K8sAuthRoleSpec("cert-manager-pg-marina", "marina", "cert-manager-pg-client", "cert-manager-pg-marina"),
    K8sAuthRoleSpec("cert-manager-pg-postgres", "postgres", "cert-manager-pg-client", "cert-manager-pg-postgres"),
)

CW_OIDC_ROLES: tuple[CwOidcRoleSpec, ...] = (
    CwOidcRoleSpec(
        "cw-human",
        "cwobject-human",
        '{"role":"human","cw_role":"cw-human","entity":{{identity.entity.name}}}',
    ),
    CwOidcRoleSpec(
        "cw-operator",
        "cwobject-operator",
        '{"role":"operator","cw_role":"cw-operator","entity":{{identity.entity.name}}}',
    ),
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
    CwOidcRoleSpec("cw-marina", "cwobject-marina", '{"service":"marina","cw_role":"cw-marina"}'),
    CwOidcRoleSpec(
        "cw-marina-public-ro",
        "cwobject-marina-public-ro",
        '{"service":"marina-public-applets","cw_role":"cw-marina-public-ro"}',
    ),
    CwOidcRoleSpec("cw-task-user", "cwobject-task-user", '{"service":"task-user","cw_role":"cw-task-user"}'),
)

SERVER_PKI_ROLES: tuple[ServerPkiRoleSpec, ...] = (
    ServerPkiRoleSpec("postgres-server", ("postgres.svc", "postgres.svc.cluster.local")),
)

PG_CLIENT_PKI_ROLES: tuple[PgClientPkiRoleSpec, ...] = (
    PgClientPkiRoleSpec("grafana", ("grafana",)),
    PgClientPkiRoleSpec("marina", ("marina", "marina_public_ro")),
    PgClientPkiRoleSpec("postgres-replication", ("streaming_replica",)),
)


@dataclass(frozen=True)
class OpenBaoConfigStackArgs:
    """Typed stack inputs for `marin-openbao-config`."""

    openbao_public_url: str
    operator_emails: tuple[str, ...]
    spokes: tuple[SpokeClusterSpec, ...]
    smoke_clusters: tuple[SmokeClusterSpec, ...] = ()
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
        iris_jwt_auth_path(self.primary_cluster)
        seen: set[str] = {self.primary_cluster}
        for cluster in (*(spoke.name for spoke in self.spokes), *(smoke.name for smoke in self.smoke_clusters)):
            if cluster in seen:
                raise ValueError(
                    f"duplicate cluster name across primary_cluster, spokes, and smoke_clusters: {cluster!r}"
                )
            seen.add(cluster)


def iris_task_user_policy_name(cluster: str) -> str:
    """Return the per-cluster entity-templated user task secret policy name."""
    return f"{IRIS_TASK_USER_POLICY_TEMPLATE}-{cluster}"


def iris_smoke_task_user_policy_name(cluster: str) -> str:
    """Return the per-cluster entity-templated smoke user task secret policy name."""
    return f"{IRIS_SMOKE_TASK_USER_POLICY_TEMPLATE}-{cluster}"


def iris_jwks_url(cluster: str) -> str:
    """Return the default Iris controller JWKS endpoint URL for a cluster."""
    return f"https://iris-{cluster}.oa.dev/.well-known/jwks.json"


def _validate_auth_accessor(accessor: str, *, label: str) -> str:
    cleaned = accessor.strip()
    if not cleaned or any(ch in cleaned for ch in (" ", "\t", "\n", "{", "}", "/")):
        raise ValueError(f"invalid OpenBao {label} auth mount accessor: {accessor!r}")
    return cleaned


def read_static_policy(name: str, *, policies_dir: Path = POLICIES_DIR) -> str:
    return (policies_dir / f"{name}.hcl").read_text(encoding="utf-8")


def render_spoke_policy(template_name: str, cluster: str, *, policies_dir: Path = POLICIES_DIR) -> str:
    """Render a per-cluster spoke HCL policy template (`{{cluster}}` -> `cluster`)."""
    template = (policies_dir / f"{template_name}.hcl").read_text(encoding="utf-8")
    return template.replace("{{cluster}}", cluster)


def render_user_self_policy(oidc_accessor: str, *, policies_dir: Path = POLICIES_DIR) -> str:
    """Render the entity-templated `user-self` policy with the `oidc` auth mount accessor."""
    cleaned = _validate_auth_accessor(oidc_accessor, label="OIDC")
    template = (policies_dir / f"{USER_SELF_POLICY}.hcl").read_text(encoding="utf-8")
    return template.replace("{{oidc_accessor}}", cleaned)


def render_iris_task_user_policy(
    iris_jwt_accessor: str,
    *,
    template_name: str = IRIS_TASK_USER_POLICY_TEMPLATE,
    policies_dir: Path = POLICIES_DIR,
) -> str:
    """Render an entity-templated Iris task user policy with a cluster's Iris JWT accessor."""
    cleaned = _validate_auth_accessor(iris_jwt_accessor, label="Iris JWT")
    template = (policies_dir / f"{template_name}.hcl").read_text(encoding="utf-8")
    return template.replace("{{iris_jwt_accessor}}", cleaned)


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


def build_server_pki_role_args(spec: ServerPkiRoleSpec) -> vault.pkisecret.SecretBackendRoleArgs:
    """Build typed `vault.pkisecret.SecretBackendRoleArgs` for an internal ServerAuth-only PKI role."""
    return vault.pkisecret.SecretBackendRoleArgs(
        backend=PKI_INT_BACKEND,
        name=spec.name,
        allowed_domains=list(spec.allowed_domains),
        allow_bare_domains=False,
        allow_subdomains=True,
        allow_glob_domains=False,
        allow_wildcard_certificates=False,
        allow_ip_sans=False,
        allow_localhost=False,
        enforce_hostnames=True,
        server_flag=True,
        client_flag=False,
        ext_key_usages=["ServerAuth"],
        key_type="any",
        key_bits=0,
        no_store=True,
        ttl=spec.ttl,
        max_ttl=spec.max_ttl,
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
        allow_wildcard_certificates=False,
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
        iris_jwt = self._create_iris_jwt_auth(args)
        self.iris_jwt_backends = iris_jwt.backends
        self.iris_jwt_roles = iris_jwt.roles
        self.iris_jwt_groups = iris_jwt.groups
        self.iris_jwt_group_aliases = iris_jwt.group_aliases
        self.policies.update(iris_jwt.policies)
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
                "irisJwtAuthPaths": sorted(self.iris_jwt_backends.keys()),
                "smokeIrisJwtAuthPaths": sorted(iris_jwt_auth_path(smoke.name) for smoke in args.smoke_clusters),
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

        oidc_accessor = vault.get_auth_backend_output(
            path=OIDC_AUTH_BACKEND,
            opts=pulumi.InvokeOutputOptions(provider=self._provider),
        ).accessor
        created[USER_SELF_POLICY] = vault.Policy(
            f"policy-{USER_SELF_POLICY}",
            name=USER_SELF_POLICY,
            policy=oidc_accessor.apply(render_user_self_policy),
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

            spoke_role_specs: list[tuple[str, str, str]] = [
                (f"iris-spoke-{spoke.name}", spoke.iris_namespace, "iris-controller"),
            ]
            if spoke.enable_finelog:
                spoke_role_specs.append((f"finelog-spoke-{spoke.name}", "iris", "finelog"))

            for role_name, namespace, service_account in spoke_role_specs:
                roles[role_name] = vault.jwt.AuthBackendRole(
                    f"jwt-role-{role_name}",
                    backend=backend.path,
                    role_name=role_name,
                    role_type="jwt",
                    user_claim="sub",
                    bound_audiences=["vault"],
                    bound_subject=f"system:serviceaccount:{namespace}:{service_account}",
                    token_policies=[role_name],
                    token_ttl=WORKLOAD_TOKEN_TTL,
                    token_max_ttl=WORKLOAD_TOKEN_MAX_TTL,
                    opts=self._child_opts(depends_on=[backend, self.policies[role_name]]),
                )
        return backends, roles

    def _create_iris_jwt_auth(self, args: OpenBaoConfigStackArgs) -> _IrisJwtAuthResources:
        """Provision per-cluster Iris workload-identity JWT mounts, policies, task role, and external team groups."""
        mount_specs = [
            *(
                _IrisJwtClusterMountSpec(
                    cluster=cluster,
                    user_policy_name=iris_task_user_policy_name(cluster),
                    user_policy_template=IRIS_TASK_USER_POLICY_TEMPLATE,
                    team_groups=IRIS_TASK_TEAM_GROUPS,
                )
                for cluster in (args.primary_cluster, *(spoke.name for spoke in args.spokes))
            ),
            *(
                _IrisJwtClusterMountSpec(
                    cluster=smoke.name,
                    user_policy_name=iris_smoke_task_user_policy_name(smoke.name),
                    user_policy_template=IRIS_SMOKE_TASK_USER_POLICY_TEMPLATE,
                    team_groups=IRIS_SMOKE_TASK_TEAM_GROUPS,
                )
                for smoke in args.smoke_clusters
            ),
        ]
        backends: dict[str, vault.jwt.AuthBackend] = {}
        policies: dict[str, vault.Policy] = {}
        roles: dict[str, vault.jwt.AuthBackendRole] = {}
        groups: dict[str, vault.identity.Group] = {}
        group_aliases: dict[str, vault.identity.GroupAlias] = {}

        for spec in mount_specs:
            auth_path = iris_jwt_auth_path(spec.cluster)
            backend = vault.jwt.AuthBackend(
                f"jwt-backend-{auth_path}",
                path=auth_path,
                type="jwt",
                jwks_url=iris_jwks_url(spec.cluster),
                bound_issuer=spec.cluster,
                jwt_supported_algs=list(IRIS_JWT_SUPPORTED_ALGS),
                opts=self._child_opts(),
            )
            backends[auth_path] = backend

            user_policy = vault.Policy(
                f"policy-{spec.user_policy_name}",
                name=spec.user_policy_name,
                policy=backend.accessor.apply(
                    lambda accessor, tmpl=spec.user_policy_template: render_iris_task_user_policy(
                        accessor,
                        template_name=tmpl,
                    )
                ),
                opts=self._child_opts(depends_on=[backend]),
            )
            policies[spec.user_policy_name] = user_policy

            task_role_key = f"{auth_path}/{IRIS_JWT_TASK_ROLE}"
            roles[task_role_key] = vault.jwt.AuthBackendRole(
                f"jwt-role-{auth_path}-{IRIS_JWT_TASK_ROLE}",
                backend=backend.path,
                role_name=IRIS_JWT_TASK_ROLE,
                role_type="jwt",
                user_claim="sub",
                groups_claim=IRIS_JWT_GROUPS_CLAIM,
                bound_audiences=[IRIS_TASK_JWT_AUDIENCE],
                bound_claims_type=BOUND_CLAIMS_TYPE_STRING,
                bound_claims={"role": IRIS_TASK_JWT_ROLE_CLAIM},
                token_policies=[spec.user_policy_name],
                token_ttl=IRIS_TASK_TOKEN_TTL,
                token_max_ttl=IRIS_TASK_TOKEN_MAX_TTL,
                token_type=IRIS_TASK_TOKEN_TYPE,
                opts=self._child_opts(depends_on=[backend, user_policy]),
            )

            # OpenBao external identity groups accept at most one GroupAlias, so each
            # cluster JWT mount gets its own external group carrying the team policy.
            for group_name, policy_name in spec.team_groups:
                group_resource_name = f"{policy_name}-{spec.cluster}"
                group = vault.identity.Group(
                    f"identity-group-{group_resource_name}",
                    name=group_resource_name,
                    type="external",
                    policies=[policy_name],
                    opts=self._child_opts(depends_on=[self.policies[policy_name]]),
                )
                groups[group_resource_name] = group
                alias_key = f"{auth_path}/{group_name}"
                group_aliases[alias_key] = vault.identity.GroupAlias(
                    f"identity-group-alias-{auth_path}-{group_name}",
                    name=group_name,
                    mount_accessor=backend.accessor,
                    canonical_id=group.id,
                    opts=self._child_opts(depends_on=[backend, group]),
                )

        return _IrisJwtAuthResources(
            backends=backends,
            policies=policies,
            roles=roles,
            groups=groups,
            group_aliases=group_aliases,
        )

    def _create_human_oidc_roles(self, args: OpenBaoConfigStackArgs) -> dict[str, vault.jwt.AuthBackendRole]:
        operator_redirect_uris = [OIDC_LOCAL_CALLBACK_URI, *OIDC_LOCAL_UI_CALLBACK_URIS]
        operator_policies = [
            OPERATOR_ADMIN_POLICY,
            CW_HUMAN_S3_POLICY,
            USER_SELF_POLICY,
            TASK_TEAM_RESEARCH_POLICY,
            TASK_TEAM_SMOKE_POLICY,
        ]
        operator_role = vault.jwt.AuthBackendRole(
            "oidc-role-operator",
            backend=OIDC_AUTH_BACKEND,
            role_name="operator",
            role_type="oidc",
            user_claim="email",
            allowed_redirect_uris=operator_redirect_uris,
            oidc_scopes=list(OIDC_SCOPES),
            bound_claims_type=BOUND_CLAIMS_TYPE_STRING,
            # pulumi-vault encodes multi-value string claims as comma-separated entries.
            bound_claims={"email": ",".join(args.operator_emails)},
            token_policies=operator_policies,
            token_ttl=HUMAN_TOKEN_TTL,
            token_max_ttl=HUMAN_TOKEN_MAX_TTL,
            opts=self._child_opts(depends_on=[self.policies[p] for p in operator_policies]),
        )
        human_s3_policies = [
            CW_HUMAN_S3_POLICY,
            USER_SELF_POLICY,
            TASK_TEAM_RESEARCH_POLICY,
            TASK_TEAM_SMOKE_POLICY,
        ]
        human_s3_role = vault.jwt.AuthBackendRole(
            f"oidc-role-{DEFAULT_OPENBAO_HUMAN_ROLE}",
            backend=OIDC_AUTH_BACKEND,
            role_name=DEFAULT_OPENBAO_HUMAN_ROLE,
            role_type="oidc",
            user_claim="email",
            allowed_redirect_uris=[OIDC_LOCAL_CALLBACK_URI],
            oidc_scopes=list(OIDC_SCOPES),
            bound_claims_type=BOUND_CLAIMS_TYPE_GLOB,
            bound_claims={"email": f"*@{args.human_allowed_email_domain}"},
            token_policies=human_s3_policies,
            token_ttl=HUMAN_TOKEN_TTL,
            token_max_ttl=HUMAN_TOKEN_MAX_TTL,
            opts=self._child_opts(depends_on=[self.policies[p] for p in human_s3_policies]),
        )
        return {"operator": operator_role, DEFAULT_OPENBAO_HUMAN_ROLE: human_s3_role}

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
            allowed_client_ids=[spec.client_id for spec in CW_OIDC_ROLES],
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
        for server_spec in SERVER_PKI_ROLES:
            role_key = f"{PKI_INT_BACKEND}/{server_spec.name}"
            created[role_key] = vault.pkisecret.SecretBackendRole(
                f"pki-int-role-{server_spec.name}",
                args=build_server_pki_role_args(server_spec),
                opts=self._child_opts(),
            )
        for pg_spec in PG_CLIENT_PKI_ROLES:
            role_key = f"{PKI_PG_CLIENT_BACKEND}/{pg_spec.name}"
            created[role_key] = vault.pkisecret.SecretBackendRole(
                f"pki-pg-client-role-{pg_spec.name}",
                args=build_pg_client_pki_role_args(pg_spec),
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


def parse_smoke_clusters_config(raw_smoke_clusters: list[dict[str, Any]]) -> tuple[SmokeClusterSpec, ...]:
    """Validate and convert stack YAML `smokeClusters` entries into typed `SmokeClusterSpec` values."""
    parsed: list[SmokeClusterSpec] = []
    for entry in raw_smoke_clusters:
        if not isinstance(entry, dict):
            raise ValueError(f"smoke cluster entry must be a mapping, got {entry!r}")
        unknown_keys = set(entry.keys()) - {"name"}
        if unknown_keys:
            raise ValueError(
                f"smoke cluster entry has unsupported keys {sorted(unknown_keys)!r}; "
                "smoke clusters only support 'name' and never receive spoke CKS OIDC settings"
            )
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"smoke cluster entry requires a non-empty string 'name', got {name!r}")
        parsed.append(SmokeClusterSpec(name=name))
    return tuple(parsed)
