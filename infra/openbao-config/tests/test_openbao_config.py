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
        if policy_file.name.startswith("cert-manager-iris-"):
            for path, caps in rules.items():
                assert not path.startswith(("secret/", "pki/"))
                assert caps == {"create", "update"}
                assert path.startswith("pki_int/sign/")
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
        # CI spoke (iris-ci) must only bind to the CI PKI policy, never prod iris-controller.
        for (backend, _role_name), inputs in jwt_roles.items():
            if backend.startswith("k8s-"):
                assert inputs["boundAudiences"] == ["vault"]
                assert inputs["boundSubject"].startswith("system:serviceaccount:")
                assert "*" not in inputs["boundSubject"]
        assert ("k8s-cw-us-west-04a", "cert-manager-iris-ci-controller") in jwt_roles
        assert ("k8s-cw-us-west-04a", "cert-manager-iris-controller") not in jwt_roles
        assert ("k8s-cw-rno2a", "cert-manager-iris-controller") in jwt_roles

        # Preserve existing Pulumi resource names for iris-spoke-* and finelog-spoke-* roles.
        jwt_resource_names = {r.name for r in mocks.resources if r.typ == "vault:jwt/authBackendRole:AuthBackendRole"}
        assert "jwt-role-iris-spoke-cw-rno2a" in jwt_resource_names
        assert "jwt-role-finelog-spoke-cw-rno2a" in jwt_resource_names
        assert "jwt-role-iris-spoke-cw-us-west-04a" in jwt_resource_names
        assert "jwt-role-cw-rno2a-cert-manager-iris-controller" in jwt_resource_names
        assert "jwt-role-cw-us-west-04a-cert-manager-iris-ci-controller" in jwt_resource_names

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
        server_roles: dict[str, dict[str, Any]] = {}
        for pki_role in pki_roles:
            assert pki_role.inputs["allowIpSans"] is False
            assert pki_role.inputs["allowLocalhost"] is False
            assert pki_role.inputs["noStore"] is True
            assert int(pki_role.inputs["maxTtl"]) <= 604800
            if pki_role.inputs["backend"] == "pki_pg_client":
                assert pki_role.inputs["serverFlag"] is False
                assert pki_role.inputs["clientFlag"] is True
            else:
                assert pki_role.inputs["backend"] == "pki_int"
                assert pki_role.inputs["serverFlag"] is True
                assert pki_role.inputs["clientFlag"] is False
                server_roles[pki_role.inputs["name"]] = pki_role.inputs
        assert server_roles["iris-controller"]["allowedDomains"] == ["iris-controller-svc.iris.svc.cluster.local"]
        assert server_roles["iris-ci-controller"]["allowedDomains"] == [
            "iris-ci-controller-svc.iris-ci.svc.cluster.local"
        ]

    return pulumi.Output.all(*(_r.id for _r in stack.pki_roles.values())).apply(_assert_pki_roles)


def test_primary_cluster_threads_into_spoke_roles_and_spokes_parser_validates_booleans() -> None:
    role_names = {spec.role_name: spec.policy for spec in build_primary_k8s_roles("cw-alt-01a")}
    assert role_names["iris-spoke-cw-alt-01a"] == "iris-spoke-cw-alt-01a"
    assert role_names["finelog-spoke-cw-alt-01a"] == "finelog-spoke-cw-alt-01a"

    with pytest.raises(ValueError, match="enableFinelog"):
        parse_spokes_config(
            [{"name": "cw-rno2a", "oidcIssuer": "https://oidc.example.com/id/1", "enableFinelog": "false"}]
        )
