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
    OPENBAO_PUBLIC_URL,
    POLICIES_DIR,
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
        if args.token == "vault:index/getAuthBackend:getAuthBackend":
            return {"accessor": "auth_oidc_test1234", "type": "oidc", **dict(args.args)}, []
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
        if policy_file.name == "user-self.hcl":
            expected_user_prefix = "{{identity.entity.aliases.{{oidc_accessor}}.name}}"
            for path, caps in rules.items():
                if path == "auth/token/create/iris-task":
                    assert caps == {"create", "update"}
                else:
                    assert path.startswith(
                        (f"secret/data/users/{expected_user_prefix}", f"secret/metadata/users/{expected_user_prefix}")
                    ), f"user-self.hcl path {path!r} must be entity-templated under secret/{{data,metadata}}/users/"
            continue
        for secret_path, caps in rules.items():
            assert caps == {"read"}, f"{policy_file.name} path {secret_path!r} must be read-only, got {caps}"
            assert not secret_path.startswith("secret/data/marin/"), f"{policy_file.name} leaked secret/marin/* access"
            if policy_file.name in {"iris-hub.hcl", "iris-spoke.hcl"}:
                forbidden = (
                    "secret/data/users/",
                    "secret/data/teams/",
                    "secret/data/ops/",
                    "secret/data/marin/",
                    "secret/data/postgres/",
                )
                assert not secret_path.startswith(forbidden), f"{policy_file.name} must not access {secret_path!r}"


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
        assert jwt_roles[("oidc", "operator")]["tokenPolicies"] == [
            "operator-admin",
            "cw-human-s3",
            "user-self",
            "task-team-research",
        ]
        human_s3 = jwt_roles[("oidc", "human-s3")]
        assert human_s3["tokenPolicies"] == ["cw-human-s3", "user-self", "task-team-research"]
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


@pulumi.runtime.test
def test_openbao_config_iris_task_token_role_blocks_ops_delegation() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    provider = vault.Provider("openbao-test", address=OPENBAO_PUBLIC_URL, skip_child_token=True)
    stack = OpenBaoConfigStack("openbao-config", _load_checked_in_args(), vault_provider=provider)

    def _assert_iris_task_isolation(_ids: list[str]) -> None:
        token_roles = {
            r.inputs["roleName"]: r.inputs
            for r in mocks.resources
            if r.typ == "vault:tokenauth/authBackendRole:AuthBackendRole"
        }
        assert "iris-task" in token_roles
        role = token_roles["iris-task"]
        assert role["orphan"] is True
        assert role["renewable"] is True
        assert role["tokenExplicitMaxTtl"] == 604800
        assert "operator-admin" in role["disallowedPolicies"]
        assert "user-self" in role["disallowedPolicies"]

        assert not role.get("allowedPoliciesGlobs"), "iris-task role must enumerate allowed policies without globs"
        allowed_exact = set(role.get("allowedPolicies", []))
        assert allowed_exact == {"default", "task-team-research"}
        for forbidden_policy in (
            "operator-admin",
            "user-self",
            "task-team-infra",
            "iris-hub",
            "iris-spoke-cw-us-east-02a",
            "finelog-hub",
            "ci-main",
            "snapshot-backup",
            "cw-human-s3",
            "ops-admin",
            "postgres",
            "marina",
        ):
            assert forbidden_policy not in allowed_exact, f"iris-task role must never allow {forbidden_policy!r}"

        policies = {
            r.inputs["name"]: r.inputs["policy"] for r in mocks.resources if r.typ == "vault:index/policy:Policy"
        }
        rendered_user_self = policies["user-self"]
        assert "{{oidc_accessor}}" not in rendered_user_self
        assert "{{identity.entity.aliases.auth_oidc_test1234.name}}" in rendered_user_self

    return pulumi.Output.all(
        stack.policies["user-self"].id,
        *(_r.id for _r in stack.token_roles.values()),
    ).apply(_assert_iris_task_isolation)


def test_primary_cluster_threads_into_spoke_roles_and_spokes_parser_validates_booleans() -> None:
    role_names = {spec.role_name: spec.policy for spec in build_primary_k8s_roles("cw-alt-01a")}
    assert role_names["iris-spoke-cw-alt-01a"] == "iris-spoke-cw-alt-01a"
    assert role_names["finelog-spoke-cw-alt-01a"] == "finelog-spoke-cw-alt-01a"

    with pytest.raises(ValueError, match="enableFinelog"):
        parse_spokes_config(
            [{"name": "cw-rno2a", "oidcIssuer": "https://oidc.example.com/id/1", "enableFinelog": "false"}]
        )
