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

    parsed_by_policy: dict[str, dict[str, set[str]]] = {}
    for policy_file in policy_files:
        rules = _parse_hcl_policy(policy_file)
        assert rules, f"{policy_file.name} has no parsed rules"
        parsed_by_policy[policy_file.name] = rules
        if policy_file.name == "operator-admin.hcl":
            assert rules["sys/raw/*"] == {"deny"}
            assert "update" in rules["identity/*"]
            continue
        if policy_file.name.startswith("cert-manager-pg-"):
            for path, caps in rules.items():
                assert not path.startswith(("secret/", "pki/"))
                assert caps == {"create", "update"}
                if policy_file.name == "cert-manager-pg-postgres.hcl":
                    assert path.startswith(("pki_int/sign/", "pki_pg_client/sign/"))
                else:
                    assert "replication" not in path
                    assert path.startswith("pki_pg_client/sign/")
            continue
        for secret_path, caps in rules.items():
            assert caps == {"read"}, f"{policy_file.name} path {secret_path!r} must be read-only, got {caps}"
            assert not secret_path.startswith("secret/data/marin/"), f"{policy_file.name} leaked secret/marin/* access"

    # Postgres and Marina policies must list explicit leaf paths (no wildcards), marina-hourly
    # is the exclusive reader of marinmirror, marina reads its VSO runtime secrets, and
    # marina-public-applets has zero KV access and uses its dedicated read-only WIF role.
    for filename in ("postgres.hcl", "marina.hcl", "marina-hourly.hcl", "marina-public-applets.hcl"):
        assert not any("*" in path for path in parsed_by_policy[filename]), f"{filename} must not use wildcards"
    marina_rules = parsed_by_policy["marina.hcl"]
    assert {
        "secret/data/marina/storage-credentials",
        "secret/data/marina/cf-access",
        "secret/data/marina/iris-cf-access",
        "secret/data/marina/finelog",
        "secret/data/shared/internal-ca",
        "identity/oidc/token/cw-marina",
    } == set(marina_rules.keys())
    assert "secret/data/marina/marinmirror" not in marina_rules

    public_applets_rules = parsed_by_policy["marina-public-applets.hcl"]
    assert not any(path.startswith("secret/") for path in public_applets_rules)
    assert "identity/oidc/token/cw-marina" not in public_applets_rules
    assert public_applets_rules == {"identity/oidc/token/cw-marina-public-ro": {"read"}}

    marinmirror_readers = [name for name, rules in parsed_by_policy.items() if "secret/data/marina/marinmirror" in rules]
    assert marinmirror_readers == ["marina-hourly.hcl"]

    # Namespace-scoped Postgres client PKI signers are isolated per consumer with zero wildcards.
    assert parsed_by_policy["cert-manager-pg-grafana.hcl"] == {"pki_pg_client/sign/grafana": {"create", "update"}}
    assert parsed_by_policy["cert-manager-pg-loom.hcl"] == {"pki_pg_client/sign/codehealth": {"create", "update"}}
    assert parsed_by_policy["cert-manager-pg-marina.hcl"] == {"pki_pg_client/sign/marina": {"create", "update"}}
    assert not any("*" in path for path in parsed_by_policy["cert-manager-pg-loom.hcl"])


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
        k8s_roles_by_name = {r.inputs["roleName"]: r.inputs for r in k8s_roles}
        for role in k8s_roles:
            names = role.inputs["boundServiceAccountNames"]
            namespaces = role.inputs["boundServiceAccountNamespaces"]
            assert len(names) == 1 and "*" not in names[0]
            assert len(namespaces) == 1 and "*" not in namespaces[0]

        loom_pki_k8s_role = k8s_roles_by_name["cert-manager-pg-loom"]
        assert loom_pki_k8s_role["boundServiceAccountNamespaces"] == ["loom"]
        assert loom_pki_k8s_role["boundServiceAccountNames"] == ["cert-manager-pg-client"]
        assert loom_pki_k8s_role["tokenPolicies"] == ["cert-manager-pg-loom"]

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

        # CoreWeave WIF OIDC roles include a dedicated read-only role for marina-public-applets.
        oidc_roles = {r.inputs["name"]: r.inputs for r in mocks.resources if r.typ == "vault:identity/oidcRole:OidcRole"}
        assert oidc_roles["cw-marina-public-ro"]["clientId"] == "cwobject-marina-public-ro"
        assert oidc_roles["cw-marina-public-ro"]["template"] == (
            '{"service":"marina-public-applets","cw_role":"cw-marina-public-ro"}'
        )

    return pulumi.Output.all(
        stack.github_auth_backend.id,
        *(_r.id for _r in stack.primary_k8s_roles.values()),
        *(_r.id for _r in stack.human_oidc_roles.values()),
        *(_r.id for _r in stack.cw_oidc_roles.values()),
    ).apply(_assert_auth_bindings)


@pulumi.runtime.test
def test_openbao_config_stack_enforces_hardened_pki_roles() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    provider = vault.Provider("openbao-test", address=OPENBAO_PUBLIC_URL, skip_child_token=True)
    stack = OpenBaoConfigStack("openbao-config", _load_checked_in_args(), vault_provider=provider)

    def _assert_pki_roles(_ids: list[str]) -> None:
        pki_roles = {
            (r.inputs["backend"], r.inputs["name"]): r.inputs
            for r in mocks.resources
            if r.typ == "vault:pkiSecret/secretBackendRole:SecretBackendRole"
        }
        assert ("pki_int", "postgres-server") in pki_roles
        assert ("pki_pg_client", "postgres-replication") in pki_roles
        assert ("pki_pg_client", "marina") in pki_roles
        assert ("pki_pg_client", "grafana") in pki_roles
        assert ("pki_pg_client", "codehealth") in pki_roles

        for (backend, name), inputs in pki_roles.items():
            assert inputs["allowIpSans"] is False
            assert inputs["allowLocalhost"] is False
            assert inputs["allowGlobDomains"] is False
            assert inputs["noStore"] is True
            assert int(inputs["maxTtl"]) <= 604800
            if backend == "pki_int":
                assert inputs["serverFlag"] is True
                assert inputs["clientFlag"] is False
                assert inputs["allowBareDomains"] is False
                assert inputs["allowSubdomains"] is True
                assert inputs["enforceHostnames"] is True
                assert inputs["extKeyUsages"] == ["ServerAuth"]
            else:
                assert backend == "pki_pg_client"
                assert inputs["serverFlag"] is False
                assert inputs["clientFlag"] is True
                assert inputs["allowBareDomains"] is True
                assert inputs["allowSubdomains"] is False
                assert inputs["enforceHostnames"] is False
                assert inputs["extKeyUsages"] == ["ClientAuth"]
                assert "postgres" not in inputs["allowedDomains"]
                if name != "postgres-replication":
                    assert "streaming_replica" not in inputs["allowedDomains"]

        codehealth_pki = pki_roles[("pki_pg_client", "codehealth")]
        assert codehealth_pki["allowedDomains"] == ["codehealth"]
        assert codehealth_pki["ttl"] == "259200"
        assert codehealth_pki["maxTtl"] == "604800"

    return pulumi.Output.all(*(_r.id for _r in stack.pki_roles.values())).apply(_assert_pki_roles)


def test_primary_cluster_threads_into_spoke_roles_and_spokes_parser_validates_booleans() -> None:
    role_names = {spec.role_name: spec.policy for spec in build_primary_k8s_roles("cw-alt-01a")}
    assert role_names["iris-spoke-cw-alt-01a"] == "iris-spoke-cw-alt-01a"
    assert role_names["finelog-spoke-cw-alt-01a"] == "finelog-spoke-cw-alt-01a"

    with pytest.raises(ValueError, match="enableFinelog"):
        parse_spokes_config(
            [{"name": "cw-rno2a", "oidcIssuer": "https://oidc.example.com/id/1", "enableFinelog": "false"}]
        )
