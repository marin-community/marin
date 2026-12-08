# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Declarative OpenBao policies, auth roles, CoreWeave WIF OIDC roles, and PKI roles.

Manages everything in OpenBao that can be safely reconciled and pruned by Pulumi:
- Static and per-cluster ACL policies (`policies/*.hcl`).
- Primary-cluster Kubernetes auth roles (`auth/kubernetes/role/*`).
- Spoke CKS stateless OIDC JWT auth backends and roles (`auth/k8s-<cluster>/*`).
- GitHub Actions JWT auth backend and branch/environment roles (`auth/github/*`).
- Human OIDC login roles (`auth/oidc/role/{operator,human-s3}`; `auth/oidc/config`
  remains out-of-band so `oidc_client_secret` never enters Pulumi state).
- OpenBao Identity OIDC provider, signing key, and CoreWeave WIF roles.
- Short-lived PKI signing roles (`pki_int/roles/*`, `pki_pg_client/roles/*`).

One-time immutable Day-0 state (Shamir init/unseal, secret mount creation, Root and
Intermediate CA private keys, and `auth/oidc/config`) stays out of Pulumi in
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

OIDC_REDIRECT_URIS: tuple[str, ...] = (
    f"{OPENBAO_PUBLIC_URL}/ui/vault/auth/oidc/oidc/callback",
    "http://localhost:8250/oidc/callback",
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
    """One namespace-scoped internal server-only TLS PKI role on `pki_int/`."""

    name: str
    allowed_domains: tuple[str, ...]
    ttl: str = PKI_LEAF_TTL
    max_ttl: str = PKI_LEAF_MAX_TTL


STATIC_POLICY_NAMES: tuple[str, ...] = (
    "operator-admin",
    "iris-hub",
    "finelog-hub",
    "loom-control-plane",
    "loom-profile-claude",
    "loom-profile-belay",
    "loom-profile-pm",
    "loom-profile-ops-report",
    "grafana",
    "cert-manager-dns01",
    "cert-manager-pg-grafana",
    "ci-main",
    "snapshot-backup",
    "cw-human-s3",
)

PRIMARY_K8S_ROLES: tuple[K8sAuthRoleSpec, ...] = (
    K8sAuthRoleSpec("snapshot-backup", "openbao", "openbao-backup", "snapshot-backup"),
    K8sAuthRoleSpec("iris-hub", "iris-hub", "iris-hub-controller", "iris-hub"),
    K8sAuthRoleSpec("finelog-hub", "finelog-hub", "finelog-hub", "finelog-hub"),
    K8sAuthRoleSpec("loom-control-plane", "loom", "loom-control-plane", "loom-control-plane"),
    K8sAuthRoleSpec("loom-profile-claude", "loom", "loom-profile-claude", "loom-profile-claude"),
    K8sAuthRoleSpec("loom-profile-belay", "loom", "loom-profile-belay", "loom-profile-belay"),
    K8sAuthRoleSpec("loom-profile-pm", "loom", "loom-profile-pm", "loom-profile-pm"),
    K8sAuthRoleSpec("loom-profile-ops-report", "loom", "loom-profile-ops-report", "loom-profile-ops-report"),
    K8sAuthRoleSpec("grafana", "grafana", "grafana", "grafana"),
    K8sAuthRoleSpec("cert-manager-dns01", "cert-manager", "cert-manager-dns01", "cert-manager-dns01"),
    K8sAuthRoleSpec("cert-manager-pg-grafana", "grafana", "cert-manager-pg-client", "cert-manager-pg-grafana"),
    K8sAuthRoleSpec(
        f"iris-spoke-{PRIMARY_CLUSTER}",
        "iris",
        "iris-controller",
        f"iris-spoke-{PRIMARY_CLUSTER}",
    ),
    K8sAuthRoleSpec(
        f"finelog-spoke-{PRIMARY_CLUSTER}",
        "iris",
        "finelog",
        f"finelog-spoke-{PRIMARY_CLUSTER}",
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
    CwOidcRoleSpec("cw-task-belay", "cwobject-task-belay", '{"service":"task-belay","cw_role":"cw-task-belay"}'),
)

PG_CLIENT_PKI_ROLES: tuple[PgClientPkiRoleSpec, ...] = (PgClientPkiRoleSpec("grafana", ("grafana",)),)

SERVER_PKI_ROLES: tuple[ServerPkiRoleSpec, ...] = ()


@dataclass(frozen=True)
class OpenBaoConfigStackArgs:
    """Typed stack inputs for `marin-openbao-config`."""

    openbao_public_url: str
    operator_emails: tuple[str, ...]
    spokes: tuple[SpokeClusterSpec, ...]
    primary_cluster: str = PRIMARY_CLUSTER

    def __post_init__(self) -> None:
        if not self.openbao_public_url.startswith("https://"):
            raise ValueError(f"openbao_public_url must use https://, got {self.openbao_public_url!r}")
        if not self.operator_emails:
            raise ValueError("operator_emails must contain at least one explicit operator email")


def read_static_policy(name: str, *, policies_dir: Path = POLICIES_DIR) -> str:
    """Load an HCL policy file from `policies_dir`."""
    return (policies_dir / f"{name}.hcl").read_text(encoding="utf-8")


def render_spoke_policy(template_name: str, cluster: str, *, policies_dir: Path = POLICIES_DIR) -> str:
    """Render a per-cluster spoke HCL policy template (`{{cluster}}` -> `cluster`)."""
    template = (policies_dir / f"{template_name}.hcl").read_text(encoding="utf-8")
    return template.replace("{{cluster}}", cluster)


def build_pg_client_pki_role_kwargs(spec: PgClientPkiRoleSpec) -> dict[str, Any]:
    """Return hardened `vault.pkisecret.SecretBackendRole` kwargs for a PostgreSQL mTLS client role."""
    return {
        "backend": PKI_PG_CLIENT_BACKEND,
        "name": spec.name,
        "allowed_domains": list(spec.allowed_cns),
        "allow_bare_domains": True,
        "allow_subdomains": False,
        "allow_glob_domains": False,
        "allow_ip_sans": False,
        "allow_localhost": False,
        "enforce_hostnames": False,
        "server_flag": False,
        "client_flag": True,
        "ext_key_usages": ["ClientAuth"],
        "key_type": "any",
        "key_bits": 0,
        "no_store": True,
        "ttl": spec.ttl,
        "max_ttl": spec.max_ttl,
    }


def build_server_pki_role_kwargs(spec: ServerPkiRoleSpec) -> dict[str, Any]:
    """Return hardened `vault.pkisecret.SecretBackendRole` kwargs for a server-only internal TLS role."""
    return {
        "backend": PKI_SERVER_INT_BACKEND,
        "name": spec.name,
        "allowed_domains": list(spec.allowed_domains),
        "allow_bare_domains": False,
        "allow_subdomains": True,
        "allow_glob_domains": False,
        "allow_ip_sans": False,
        "allow_localhost": False,
        "enforce_hostnames": True,
        "server_flag": True,
        "client_flag": False,
        "ext_key_usages": ["ServerAuth"],
        "key_type": "any",
        "key_bits": 0,
        "no_store": True,
        "ttl": spec.ttl,
        "max_ttl": spec.max_ttl,
    }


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
        self.primary_k8s_roles = self._create_primary_k8s_roles()
        self.spoke_auth_backends, self.spoke_jwt_roles = self._create_spoke_jwt_auth(args)
        self.github_auth_backend, self.github_roles = self._create_github_auth(args)
        self.human_oidc_roles = self._create_human_oidc_roles(args)
        self.identity_oidc, self.cw_oidc_key, self.cw_oidc_roles = self._create_cw_wif_oidc(args)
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

        all_clusters = (args.primary_cluster, *(spoke.name for spoke in args.spokes))
        for cluster in all_clusters:
            for template_name in ("iris-spoke", "finelog-spoke"):
                policy_name = f"{template_name}-{cluster}"
                created[policy_name] = vault.Policy(
                    f"policy-{policy_name}",
                    name=policy_name,
                    policy=render_spoke_policy(template_name, cluster),
                    opts=self._child_opts(),
                )
        return created

    def _create_primary_k8s_roles(self) -> dict[str, vault.kubernetes.AuthBackendRole]:
        created: dict[str, vault.kubernetes.AuthBackendRole] = {}
        for spec in PRIMARY_K8S_ROLES:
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
                bound_claims_type="string",
                bound_claims=dict(spec.bound_claims),
                token_policies=[spec.policy],
                token_ttl=spec.token_ttl,
                token_max_ttl=spec.token_max_ttl,
                opts=self._child_opts(depends_on=[backend, self.policies[spec.policy]]),
            )
        return backend, roles

    def _create_human_oidc_roles(self, args: OpenBaoConfigStackArgs) -> dict[str, vault.jwt.AuthBackendRole]:
        operator_role = vault.jwt.AuthBackendRole(
            "oidc-role-operator",
            backend=OIDC_AUTH_BACKEND,
            role_name="operator",
            role_type="oidc",
            user_claim="email",
            allowed_redirect_uris=list(OIDC_REDIRECT_URIS),
            oidc_scopes=list(OIDC_SCOPES),
            bound_claims_type="string",
            # OpenBao's JWT/OIDC backend expects comma-separated values or JSON array strings in
            # Terraform/Pulumi vault provider's map[string]string `bound_claims`.
            bound_claims={"email": ",".join(args.operator_emails)},
            token_policies=["operator-admin", "cw-human-s3"],
            token_ttl=HUMAN_TOKEN_TTL,
            token_max_ttl=HUMAN_TOKEN_MAX_TTL,
            opts=self._child_opts(depends_on=[self.policies["operator-admin"], self.policies["cw-human-s3"]]),
        )
        human_s3_role = vault.jwt.AuthBackendRole(
            "oidc-role-human-s3",
            backend=OIDC_AUTH_BACKEND,
            role_name="human-s3",
            role_type="oidc",
            user_claim="email",
            allowed_redirect_uris=list(OIDC_REDIRECT_URIS),
            oidc_scopes=list(OIDC_SCOPES),
            bound_claims_type="string",
            token_policies=["cw-human-s3"],
            token_ttl=HUMAN_TOKEN_TTL,
            token_max_ttl=HUMAN_TOKEN_MAX_TTL,
            opts=self._child_opts(depends_on=[self.policies["cw-human-s3"]]),
        )
        return {"operator": operator_role, "human-s3": human_s3_role}

    def _create_cw_wif_oidc(
        self,
        args: OpenBaoConfigStackArgs,
    ) -> tuple[vault.identity.Oidc, vault.identity.OidcKey, dict[str, vault.identity.OidcRole]]:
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
        return identity_oidc, cw_key, roles

    def _create_pki_roles(self) -> dict[str, vault.pkisecret.SecretBackendRole]:
        created: dict[str, vault.pkisecret.SecretBackendRole] = {}
        for pg_spec in PG_CLIENT_PKI_ROLES:
            role_key = f"{PKI_PG_CLIENT_BACKEND}/{pg_spec.name}"
            created[role_key] = vault.pkisecret.SecretBackendRole(
                f"pki-pg-client-role-{pg_spec.name}",
                **build_pg_client_pki_role_kwargs(pg_spec),
                opts=self._child_opts(),
            )
        for srv_spec in SERVER_PKI_ROLES:
            role_key = f"{PKI_SERVER_INT_BACKEND}/{srv_spec.name}"
            created[role_key] = vault.pkisecret.SecretBackendRole(
                f"pki-server-role-{srv_spec.name}",
                **build_server_pki_role_kwargs(srv_spec),
                opts=self._child_opts(),
            )
        return created


def parse_spokes_config(raw_spokes: list[dict[str, Any]]) -> tuple[SpokeClusterSpec, ...]:
    """Validate and convert stack YAML `spokes` entries into typed `SpokeClusterSpec` values."""
    return tuple(
        SpokeClusterSpec(
            name=str(entry["name"]),
            oidc_issuer=str(entry["oidcIssuer"]),
            iris_namespace=str(entry.get("irisNamespace", "iris")),
            enable_finelog=bool(entry.get("enableFinelog", True)),
        )
        for entry in raw_spokes
    )
