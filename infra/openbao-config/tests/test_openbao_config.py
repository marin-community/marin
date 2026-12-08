# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Security invariant tests for declarative OpenBao policies, auth roles, and PKI roles."""

import re
from pathlib import Path
from typing import Any

import pulumi
import pulumi_vault as vault
import yaml
from openbao_config import (  # pyrefly: ignore[missing-import]
    OPENBAO_PUBLIC_URL,
    POLICIES_DIR,
    OpenBaoConfigStack,
    OpenBaoConfigStackArgs,
    PgClientPkiRoleSpec,
    ServerPkiRoleSpec,
    build_pg_client_pki_role_kwargs,
    build_server_pki_role_kwargs,
    parse_spokes_config,
)
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks

OPENBAO_CONFIG_DIR = Path(__file__).resolve().parents[1]

_HCL_PATH_BLOCK_RE = re.compile(
    r'path\s+"([^"]+)"\s*\{\s*capabilities\s*=\s*\[([^\]]*)\]\s*\}',
    re.MULTILINE,
)


def _parse_hcl_policy(path: Path) -> dict[str, set[str]]:
    text = path.read_text(encoding="utf-8")
    rules: dict[str, set[str]] = {}
    for match in _HCL_PATH_BLOCK_RE.finditer(text):
        secret_path = match.group(1)
        caps = {cap.strip().strip('"') for cap in match.group(2).split(",") if cap.strip()}
        rules[secret_path] = caps
    return rules


class _RecordingMocks(Mocks):
    def __init__(self) -> None:
        self.resources: list[MockResourceArgs] = []

    def new_resource(self, args: MockResourceArgs) -> tuple[str | None, dict[Any, Any]]:
        self.resources.append(args)
        return f"{args.name}-id", dict(args.inputs)

    def call(self, args: MockCallArgs) -> tuple[dict[Any, Any], list[tuple[str, str]] | None]:
        return dict(args.args), []


def _load_checked_in_args() -> OpenBaoConfigStackArgs:
    raw = yaml.safe_load((OPENBAO_CONFIG_DIR / "Pulumi.cw-us-east-02a.yaml").read_text(encoding="utf-8"))["config"]
    return OpenBaoConfigStackArgs(
        openbao_public_url=raw["marin-openbao-config:openbaoAddress"],
        operator_emails=tuple(raw["marin-openbao-config:operatorEmails"]),
        spokes=parse_spokes_config(raw["marin-openbao-config:spokes"]),
        primary_cluster=raw["marin-openbao-config:primaryCluster"],
    )


def test_hcl_policies_enforce_least_privilege_isolation() -> None:
    expected_policies = {
        "operator-admin.hcl",
        "iris-hub.hcl",
        "iris-spoke.hcl",
        "finelog-hub.hcl",
        "finelog-spoke.hcl",
        "loom-control-plane.hcl",
        "loom-profile-claude.hcl",
        "loom-profile-belay.hcl",
        "loom-profile-pm.hcl",
        "loom-profile-ops-report.hcl",
        "grafana.hcl",
        "cert-manager-dns01.hcl",
        "cert-manager-pg-grafana.hcl",
        "ci-main.hcl",
        "snapshot-backup.hcl",
        "cw-human-s3.hcl",
    }
    assert {p.name for p in POLICIES_DIR.glob("*.hcl")} == expected_policies

    read_only_policies = expected_policies - {"operator-admin.hcl", "cert-manager-pg-grafana.hcl"}
    for filename in sorted(read_only_policies):
        rules = _parse_hcl_policy(POLICIES_DIR / filename)
        assert rules, f"{filename} has no parsed rules"
        for secret_path, caps in rules.items():
            assert caps == {"read"}, f"{filename} path {secret_path!r} must be read-only, got {caps}"
            assert not secret_path.startswith("secret/data/marin/"), f"{filename} leaked secret/marin/* access"

    # Namespace PKI policies never grant KV reads, root CA access, or replication signing.
    pg_grafana_rules = _parse_hcl_policy(POLICIES_DIR / "cert-manager-pg-grafana.hcl")
    assert pg_grafana_rules
    for path, caps in pg_grafana_rules.items():
        assert not path.startswith(("secret/", "pki/"))
        assert caps == {"create", "update"}
        assert "replication" not in path
        assert path.startswith("pki_pg_client/sign/")

    operator_rules = _parse_hcl_policy(POLICIES_DIR / "operator-admin.hcl")
    assert operator_rules["sys/raw/*"] == {"deny"}
    assert "update" in operator_rules["identity/*"]


@pulumi.runtime.test
def test_openbao_config_stack_enforces_strict_auth_bindings_and_no_secret_values() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    provider = vault.Provider("openbao-test", address=OPENBAO_PUBLIC_URL, skip_child_token=True)
    stack = OpenBaoConfigStack("openbao-config", _load_checked_in_args(), vault_provider=provider)

    def _assert_invariants(_ids: list[str]) -> None:
        # Never manage auth/oidc/config or KV secret values in Pulumi state.
        for resource in mocks.resources:
            assert "oidcClientSecret" not in resource.inputs
            assert not resource.typ.startswith("vault:kv/")

        # Primary K8s roles must bind one concrete (namespace, SA) pair with zero wildcards.
        k8s_roles = [r for r in mocks.resources if r.typ == "vault:kubernetes/authBackendRole:AuthBackendRole"]
        assert k8s_roles
        for role in k8s_roles:
            names = role.inputs["boundServiceAccountNames"]
            namespaces = role.inputs["boundServiceAccountNamespaces"]
            assert len(names) == 1 and "*" not in names[0]
            assert len(namespaces) == 1 and "*" not in namespaces[0]

        # Spoke JWT roles bind exact system:serviceaccount:<ns>:<sa> subjects and audience "vault";
        # GitHub CI roles stay pinned to marin-community/marin on main or production only.
        jwt_roles = {
            (r.inputs["backend"], r.inputs["roleName"]): r.inputs
            for r in mocks.resources
            if r.typ == "vault:jwt/authBackendRole:AuthBackendRole"
        }
        ci_main = jwt_roles[("github", "ci-main")]
        assert ci_main["boundClaims"] == {"repository": "marin-community/marin", "ref": "refs/heads/main"}
        ci_prod = jwt_roles[("github", "ci-production")]
        assert ci_prod["boundClaims"] == {"repository": "marin-community/marin", "environment": "production"}

        operator_oidc = jwt_roles[("oidc", "operator")]
        assert "email" in operator_oidc["boundClaims"]
        assert "operator-admin" in operator_oidc["tokenPolicies"]
        human_s3 = jwt_roles[("oidc", "human-s3")]
        assert human_s3["tokenPolicies"] == ["cw-human-s3"]

        for (backend, _role_name), inputs in jwt_roles.items():
            if backend.startswith("k8s-"):
                assert inputs["boundAudiences"] == ["vault"]
                assert inputs["boundSubject"].startswith("system:serviceaccount:")
                assert "*" not in inputs["boundSubject"]

        # PKI client roles must be ClientAuth-only, no IP/localhost SANs, no_store=True, max_ttl <= 7d.
        pki_roles = [r for r in mocks.resources if r.typ == "vault:pkiSecret/secretBackendRole:SecretBackendRole"]
        assert pki_roles
        for pki_role in pki_roles:
            assert pki_role.inputs["allowIpSans"] is False
            assert pki_role.inputs["allowLocalhost"] is False
            assert pki_role.inputs["noStore"] is True
            assert int(pki_role.inputs["maxTtl"]) <= 604800
            if pki_role.inputs["backend"] == "pki_pg_client":
                assert pki_role.inputs["serverFlag"] is False
                assert pki_role.inputs["clientFlag"] is True

    return pulumi.Output.all(
        stack.github_auth_backend.id,
        stack.cw_oidc_key.id,
        *(_r.id for _r in stack.primary_k8s_roles.values()),
        *(_r.id for _r in stack.pki_roles.values()),
    ).apply(_assert_invariants)


def test_pki_role_builders_keep_server_and_client_flags_disjoint() -> None:
    pg_kwargs = build_pg_client_pki_role_kwargs(PgClientPkiRoleSpec("marina", ("marina", "marina_public_ro")))
    srv_kwargs = build_server_pki_role_kwargs(ServerPkiRoleSpec("postgres-server", ("postgres.svc.cluster.local",)))

    assert pg_kwargs["server_flag"] is False and pg_kwargs["client_flag"] is True
    assert srv_kwargs["server_flag"] is True and srv_kwargs["client_flag"] is False
    assert pg_kwargs["allow_ip_sans"] is False and pg_kwargs["allow_localhost"] is False
    assert srv_kwargs["allow_ip_sans"] is False and srv_kwargs["allow_localhost"] is False
    assert pg_kwargs["backend"] != srv_kwargs["backend"]
