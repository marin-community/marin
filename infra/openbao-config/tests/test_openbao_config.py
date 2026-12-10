# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Security invariant tests for declarative OpenBao policies, auth roles, and PKI roles."""

import re
from pathlib import Path
from typing import Any

import pulumi
import pulumi_vault as vault
import pytest
import yaml
from openbao_config import (  # pyrefly: ignore[missing-import]
    K8S_AUTH_BACKEND,
    OPENBAO_PUBLIC_URL,
    POLICIES_DIR,
    WORKLOAD_TOKEN_MAX_TTL,
    WORKLOAD_TOKEN_TTL,
    OpenBaoConfigStack,
    OpenBaoConfigStackArgs,
    build_primary_k8s_roles,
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
    policy_files = sorted(POLICIES_DIR.glob("*.hcl"))
    assert policy_files

    for policy_file in policy_files:
        rules = _parse_hcl_policy(policy_file)
        assert rules, f"{policy_file.name} has no parsed rules"
        if policy_file.name == "operator-admin.hcl":
            assert rules["sys/raw/*"] == {"deny"}
            assert "update" in rules["identity/*"]
            continue
        if policy_file.name.startswith("cert-manager-pg-"):
            for path, caps in rules.items():
                assert not path.startswith(("secret/", "pki/"))
                assert caps == {"create", "update"}
                assert "replication" not in path
                assert path.startswith("pki_pg_client/sign/")
            continue
        for secret_path, caps in rules.items():
            assert caps == {"read"}, f"{policy_file.name} path {secret_path!r} must be read-only, got {caps}"
            assert not secret_path.startswith("secret/data/marin/"), f"{policy_file.name} leaked secret/marin/* access"


@pulumi.runtime.test
def test_openbao_config_stack_never_stores_secrets_and_pins_auth_bindings() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    provider = vault.Provider("openbao-test", address=OPENBAO_PUBLIC_URL, skip_child_token=True)
    stack = OpenBaoConfigStack("openbao-config", _load_checked_in_args(), vault_provider=provider)

    def _assert_auth_bindings(_ids: list[str]) -> None:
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

        jwt_roles = {
            (r.inputs["backend"], r.inputs["roleName"]): r.inputs
            for r in mocks.resources
            if r.typ == "vault:jwt/authBackendRole:AuthBackendRole"
        }
        assert jwt_roles[("github", "ci-main")]["boundClaims"] == {
            "repository": "marin-community/marin",
            "ref": "refs/heads/main",
        }
        assert jwt_roles[("github", "ci-production")]["boundClaims"] == {
            "repository": "marin-community/marin",
            "environment": "production",
        }
        assert "email" in jwt_roles[("oidc", "operator")]["boundClaims"]
        human_s3 = jwt_roles[("oidc", "human-s3")]
        assert human_s3["tokenPolicies"] == ["cw-human-s3"]
        assert human_s3["boundClaimsType"] == "glob"
        assert human_s3["boundClaims"] == {"email": "*@openathena.ai"}

        # Spoke JWT roles require audience "vault" and a concrete K8s serviceaccount subject.
        for (backend, _role_name), inputs in jwt_roles.items():
            if backend.startswith("k8s-"):
                assert inputs["boundAudiences"] == ["vault"]
                assert inputs["boundSubject"].startswith("system:serviceaccount:")
                assert "*" not in inputs["boundSubject"]

    return pulumi.Output.all(
        stack.github_auth_backend.id,
        *(_r.id for _r in stack.primary_k8s_roles.values()),
        *(_r.id for _r in stack.human_oidc_roles.values()),
    ).apply(_assert_auth_bindings)


@pulumi.runtime.test
def test_openbao_config_stack_enforces_hardened_pki_client_roles() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    provider = vault.Provider("openbao-test", address=OPENBAO_PUBLIC_URL, skip_child_token=True)
    stack = OpenBaoConfigStack("openbao-config", _load_checked_in_args(), vault_provider=provider)

    def _assert_pki_roles(_ids: list[str]) -> None:
        pki_roles = [r for r in mocks.resources if r.typ == "vault:pkiSecret/secretBackendRole:SecretBackendRole"]
        assert pki_roles
        for pki_role in pki_roles:
            assert pki_role.inputs["backend"] == "pki_pg_client"
            assert pki_role.inputs["serverFlag"] is False
            assert pki_role.inputs["clientFlag"] is True
            assert pki_role.inputs["allowIpSans"] is False
            assert pki_role.inputs["allowLocalhost"] is False
            assert pki_role.inputs["noStore"] is True
            assert int(pki_role.inputs["maxTtl"]) <= 604800

    return pulumi.Output.all(*(_r.id for _r in stack.pki_roles.values())).apply(_assert_pki_roles)


def test_primary_cluster_threads_into_spoke_roles_and_spokes_parser_validates_booleans() -> None:
    role_names = {spec.role_name: spec.policy for spec in build_primary_k8s_roles("cw-alt-01a")}
    assert role_names["iris-spoke-cw-alt-01a"] == "iris-spoke-cw-alt-01a"
    assert role_names["finelog-spoke-cw-alt-01a"] == "finelog-spoke-cw-alt-01a"

    with pytest.raises(ValueError, match="enableFinelog"):
        parse_spokes_config(
            [{"name": "cw-rno2a", "oidcIssuer": "https://oidc.example.com/id/1", "enableFinelog": "false"}]
        )


def test_loom_policies_enforce_explicit_leaf_paths_and_isolation() -> None:
    expected_loom_policies: dict[str, dict[str, set[str]]] = {
        "loom-control-plane.hcl": {
            "secret/data/loom/control-plane/env": {"read"},
            "secret/data/loom/control-plane/marina-cf-access": {"read"},
            "secret/data/shared/internal-ca": {"read"},
        },
        "loom-profile-belay.hcl": {
            "secret/data/loom/profiles/belay/env": {"read"},
        },
        "loom-profile-claude.hcl": {
            "secret/data/loom/profiles/claude/env": {"read"},
        },
        "loom-profile-ops-report.hcl": {
            "secret/data/loom/profiles/ops-report/env": {"read"},
        },
        "loom-profile-pm.hcl": {
            "secret/data/loom/profiles/pm/env": {"read"},
        },
    }

    parsed_by_policy = {policy_file.name: _parse_hcl_policy(policy_file) for policy_file in POLICIES_DIR.glob("*.hcl")}

    for filename, expected_rules in expected_loom_policies.items():
        assert filename in parsed_by_policy, f"missing expected Loom policy {filename}"
        rules = parsed_by_policy[filename]
        assert rules == expected_rules, f"{filename} rules drifted: {rules!r} != {expected_rules!r}"
        assert not any("*" in path or "+" in path for path in rules), f"{filename} must not use wildcards"

    # Control-plane policy must never read any per-profile secret path.
    cp_paths = set(parsed_by_policy["loom-control-plane.hcl"])
    assert not any(path.startswith("secret/data/loom/profiles/") for path in cp_paths)

    # Profile policies must never read control-plane secrets, shared CA, or another profile's secrets.
    profile_bundles = ("belay", "claude", "ops-report", "pm")
    for bundle in profile_bundles:
        filename = f"loom-profile-{bundle}.hcl"
        rules = parsed_by_policy[filename]
        assert "secret/data/loom/control-plane/env" not in rules
        assert "secret/data/loom/control-plane/marina-cf-access" not in rules
        assert "secret/data/shared/internal-ca" not in rules
        for other in profile_bundles:
            if other != bundle:
                assert f"secret/data/loom/profiles/{other}/env" not in rules

    # No non-admin policy outside Loom's own policies may read any `secret/data/loom/` path,
    # and every Loom secret leaf has exactly one non-admin reader.
    non_admin_policies = {name: rules for name, rules in parsed_by_policy.items() if name != "operator-admin.hcl"}
    for name, rules in non_admin_policies.items():
        if name not in expected_loom_policies:
            assert not any(path.startswith("secret/data/loom/") for path in rules), f"{name} leaked secret/data/loom/*"

    for control_plane_leaf in (
        "secret/data/loom/control-plane/env",
        "secret/data/loom/control-plane/marina-cf-access",
    ):
        readers = [name for name, rules in non_admin_policies.items() if control_plane_leaf in rules]
        assert readers == ["loom-control-plane.hcl"]

    for bundle in profile_bundles:
        leaf = f"secret/data/loom/profiles/{bundle}/env"
        readers = [name for name, rules in non_admin_policies.items() if leaf in rules]
        assert readers == [f"loom-profile-{bundle}.hcl"]


@pulumi.runtime.test
def test_openbao_config_stack_registers_loom_policies_and_k8s_roles_matching_loom_cw() -> pulumi.Output[None]:
    loom_cw_cfg = yaml.safe_load(
        (OPENBAO_CONFIG_DIR.parent / "loom-cw" / "Pulumi.cw-us-east-02a.yaml").read_text(encoding="utf-8")
    )["config"]
    loom_namespace = loom_cw_cfg["marin-loom-cw:namespace"]
    loom_auth_mount = loom_cw_cfg["marin-loom-cw:vaultAuthMount"]
    profile_bundles = loom_cw_cfg["marin-loom-cw:profileSecretBundles"]
    expected_loom_roles = ["loom-control-plane", *(f"loom-profile-{bundle}" for bundle in profile_bundles)]

    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    provider = vault.Provider("openbao-test", address=OPENBAO_PUBLIC_URL, skip_child_token=True)
    stack = OpenBaoConfigStack("openbao-config", _load_checked_in_args(), vault_provider=provider)

    def _assert_loom_bindings(_ids: list[str]) -> None:
        policies = {
            r.inputs["name"]: r.inputs["policy"] for r in mocks.resources if r.typ == "vault:index/policy:Policy"
        }
        k8s_roles = {
            r.inputs["roleName"]: r.inputs
            for r in mocks.resources
            if r.typ == "vault:kubernetes/authBackendRole:AuthBackendRole"
        }

        assert loom_auth_mount == K8S_AUTH_BACKEND
        for role_name in expected_loom_roles:
            assert role_name in policies, f"missing OpenBao policy resource for {role_name}"
            assert policies[role_name] == (POLICIES_DIR / f"{role_name}.hcl").read_text(encoding="utf-8")
            assert "*" not in policies[role_name], f"OpenBao policy {role_name} must not contain wildcards"

            assert role_name in k8s_roles, f"missing OpenBao K8s auth role resource for {role_name}"
            role = k8s_roles[role_name]
            assert role["backend"] == K8S_AUTH_BACKEND
            assert role["boundServiceAccountNamespaces"] == [loom_namespace]
            assert role["boundServiceAccountNames"] == [role_name]
            assert role["tokenPolicies"] == [role_name]
            assert role["tokenTtl"] == WORKLOAD_TOKEN_TTL
            assert role["tokenMaxTtl"] == WORKLOAD_TOKEN_MAX_TTL

        # The Loom pod's own runtime SA (`loom-server`, automountServiceAccountToken=false) must never
        # have an OpenBao Kubernetes auth role; only VSO's dedicated per-scope SAs authenticate.
        assert "loom-server" not in k8s_roles
        for role_name, role in k8s_roles.items():
            assert "loom-server" not in role["boundServiceAccountNames"], f"{role_name} must not bind loom-server"

    return pulumi.Output.all(
        *(stack.policies[name].id for name in expected_loom_roles),
        *(stack.primary_k8s_roles[name].id for name in expected_loom_roles),
    ).apply(_assert_loom_bindings)
