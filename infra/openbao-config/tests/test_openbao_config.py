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
    CW_OIDC_ROLES,
    IRIS_JWT_GROUPS_CLAIM,
    IRIS_JWT_TASK_ROLE,
    OPENBAO_PUBLIC_URL,
    POLICIES_DIR,
    TASK_TEAM_RESEARCH_POLICY,
    TASK_TEAM_SMOKE_POLICY,
    USER_SELF_POLICY,
    OpenBaoConfigStack,
    OpenBaoConfigStackArgs,
    SmokeClusterSpec,
    SpokeClusterSpec,
    build_primary_k8s_roles,
    iris_jwt_auth_path,
    iris_smoke_task_user_policy_name,
    iris_task_user_policy_name,
    parse_smoke_clusters_config,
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
        outputs = dict(args.inputs)
        if args.typ == "vault:jwt/authBackend:AuthBackend":
            path = str(args.inputs.get("path", args.name)).replace("-", "_")
            outputs["accessor"] = f"auth_jwt_{path}_accessor"
        return f"{args.name}-id", outputs

    def call(self, args: MockCallArgs) -> tuple[dict[Any, Any], list[tuple[str, str]] | None]:
        if args.token == "vault:index/getAuthBackend:getAuthBackend":
            return {**dict(args.args), "accessor": "auth_oidc_test1234"}, []
        return dict(args.args), []


def _load_checked_in_args() -> OpenBaoConfigStackArgs:
    raw = yaml.safe_load((OPENBAO_CONFIG_DIR / "Pulumi.cw-us-east-02a.yaml").read_text(encoding="utf-8"))["config"]
    return OpenBaoConfigStackArgs(
        openbao_public_url=raw["marin-openbao-config:openbaoAddress"],
        operator_emails=tuple(raw["marin-openbao-config:operatorEmails"]),
        spokes=parse_spokes_config(raw["marin-openbao-config:spokes"]),
        smoke_clusters=parse_smoke_clusters_config(raw.get("marin-openbao-config:smokeClusters") or []),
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
        if policy_file.name == "user-self.hcl":
            expected_data = "secret/data/tasks/users/{{identity.entity.aliases.{{oidc_accessor}}.name}}/*"
            expected_meta = "secret/metadata/tasks/users/{{identity.entity.aliases.{{oidc_accessor}}.name}}/*"
            expected_root = "secret/metadata/tasks/users/{{identity.entity.aliases.{{oidc_accessor}}.name}}"
            assert set(rules.keys()) == {expected_data, expected_meta, expected_root}
            assert rules[expected_data] == {"create", "read", "update", "delete", "list"}
            assert rules[expected_meta] == {"create", "read", "update", "delete", "list"}
            assert rules[expected_root] == {"list"}
            continue
        if policy_file.name == "iris-task-user.hcl":
            expected = "secret/data/tasks/users/{{identity.entity.aliases.{{iris_jwt_accessor}}.name}}/*"
            assert rules == {expected: {"read"}}
            continue
        if policy_file.name == "iris-task-user-smoke.hcl":
            expected = "secret/data/tasks/users/{{identity.entity.aliases.{{iris_jwt_accessor}}.name}}/smoke/*"
            assert rules == {expected: {"read"}}
            continue
        for secret_path, caps in rules.items():
            assert caps == {"read"}, f"{policy_file.name} path {secret_path!r} must be read-only, got {caps}"
            assert not secret_path.startswith("secret/data/marin/"), f"{policy_file.name} leaked secret/marin/* access"

    # Postgres and Marina policies must list explicit leaf paths (no wildcards), marina-hourly
    # is the exclusive reader of marinmirror, marina reads its VSO runtime secrets, and
    # marina-public-applets has zero KV access and uses its dedicated read-only WIF role.
    for filename in ("postgres.hcl", "marina.hcl", "marina-hourly.hcl", "marina-public-applets.hcl"):
        assert not any("*" in path for path in parsed_by_policy[filename]), f"{filename} must not use wildcards"
    assert parsed_by_policy["postgres.hcl"] == {"secret/data/postgres/barman-s3": {"read"}}
    assert "secret/data/postgres/superuser" not in parsed_by_policy["postgres.hcl"]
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

    args = _load_checked_in_args()
    provider = vault.Provider("openbao-test", address=OPENBAO_PUBLIC_URL, skip_child_token=True)
    stack = OpenBaoConfigStack("openbao-config", args, vault_provider=provider)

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

        jwt_backends = {
            r.inputs["path"]: r.inputs for r in mocks.resources if r.typ == "vault:jwt/authBackend:AuthBackend"
        }
        prod_clusters = (args.primary_cluster, *(spoke.name for spoke in args.spokes))
        smoke_clusters = tuple(smoke.name for smoke in args.smoke_clusters)
        assert smoke_clusters == ("cw-us-west-04a",)
        expected_jwt_paths = {spoke.auth_path for spoke in args.spokes} | {
            iris_jwt_auth_path(cluster) for cluster in (*prod_clusters, *smoke_clusters)
        }
        assert set(jwt_backends.keys()) == expected_jwt_paths

        jwt_roles = {
            (r.inputs["backend"], r.inputs["roleName"]): r.inputs
            for r in mocks.resources
            if r.typ == "vault:jwt/authBackendRole:AuthBackendRole"
        }
        operator_oidc = jwt_roles[("oidc", "operator")]
        assert "email" in operator_oidc["boundClaims"]
        assert "http://localhost:8250/oidc/callback" in operator_oidc["allowedRedirectUris"]
        assert all("openbao.oa.dev/ui/" not in uri for uri in operator_oidc["allowedRedirectUris"])
        assert set(operator_oidc["tokenPolicies"]) == {
            "operator-admin",
            "cw-human-s3",
            USER_SELF_POLICY,
            TASK_TEAM_RESEARCH_POLICY,
            TASK_TEAM_SMOKE_POLICY,
        }
        human_s3 = jwt_roles[("oidc", "human-s3")]
        assert human_s3["tokenPolicies"] == [
            "cw-human-s3",
            USER_SELF_POLICY,
            TASK_TEAM_RESEARCH_POLICY,
            TASK_TEAM_SMOKE_POLICY,
        ]
        assert human_s3["boundClaimsType"] == "glob"
        assert human_s3["boundClaims"] == {"email": "*@openathena.ai"}
        assert human_s3["allowedRedirectUris"] == ["http://localhost:8250/oidc/callback"]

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

        # Iris workload-identity JWT backends enforce EdDSA, audience "openbao",
        # 300s TTL ceiling, a single role per mount with external group aliases,
        # and policies restricted strictly to secret/{data,metadata}/tasks/*.
        policies = {
            r.inputs["name"]: r.inputs["policy"] for r in mocks.resources if r.typ == "vault:index/policy:Policy"
        }
        rendered_user_self = policies[USER_SELF_POLICY]
        assert "{{oidc_accessor}}" not in rendered_user_self
        assert "{{identity.entity.aliases.auth_oidc_test1234.name}}" in rendered_user_self
        assert "secret/iris/" not in rendered_user_self
        assert "secret/marin/" not in rendered_user_self

        identity_groups = {r.inputs["name"]: r.inputs for r in mocks.resources if r.typ == "vault:identity/group:Group"}
        group_aliases = {
            (r.inputs["mountAccessor"], r.inputs["name"]): r.inputs
            for r in mocks.resources
            if r.typ == "vault:identity/groupAlias:GroupAlias"
        }

        def _assert_iris_jwt_mount(
            cluster: str,
            *,
            user_policy_name: str,
            user_path_suffix: str,
            team_group: str,
            team_policy: str,
        ) -> tuple[str, str]:
            auth_path = iris_jwt_auth_path(cluster)
            backend_inputs = jwt_backends[auth_path]
            assert backend_inputs["jwtSupportedAlgs"] == ["EdDSA"]
            assert backend_inputs["boundIssuer"] == cluster
            assert backend_inputs["jwksUrl"] == f"https://iris-{cluster}.oa.dev/.well-known/jwks.json"

            rendered_user_policy = policies[user_policy_name]
            expected_accessor = f"auth_jwt_{auth_path.replace('-', '_')}_accessor"
            assert "{{iris_jwt_accessor}}" not in rendered_user_policy
            expected_path = (
                f"secret/data/tasks/users/{{{{identity.entity.aliases.{expected_accessor}.name}}}}/{user_path_suffix}"
            )
            assert f'path "{expected_path}"' in rendered_user_policy
            assert "secret/data/iris/" not in rendered_user_policy
            assert "secret/data/marin/" not in rendered_user_policy
            assert "secret/data/finelog/" not in rendered_user_policy
            assert "identity/oidc/token/" not in rendered_user_policy

            mount_roles = [role for (backend, role) in jwt_roles if backend == auth_path]
            assert mount_roles == [IRIS_JWT_TASK_ROLE]
            task_role = jwt_roles[(auth_path, IRIS_JWT_TASK_ROLE)]
            assert task_role["boundAudiences"] == ["openbao"]
            assert task_role["groupsClaim"] == IRIS_JWT_GROUPS_CLAIM
            assert task_role["tokenPolicies"] == [user_policy_name]
            assert task_role["tokenMaxTtl"] <= 300

            group_name = f"{team_policy}-{cluster}"
            assert identity_groups[group_name]["type"] == "external"
            assert identity_groups[group_name]["policies"] == [team_policy]
            alias = group_aliases[(expected_accessor, team_group)]
            assert alias["canonicalId"] == f"identity-group-{group_name}-id"
            return expected_accessor, rendered_user_policy

        for cluster in prod_clusters:
            _assert_iris_jwt_mount(
                cluster,
                user_policy_name=iris_task_user_policy_name(cluster),
                user_path_suffix="*",
                team_group="research",
                team_policy=TASK_TEAM_RESEARCH_POLICY,
            )

        # Smoke clusters are strictly isolated from production spokes, CoreWeave WIF OIDC,
        # production personal secrets, and the `research` team group.
        for cluster in smoke_clusters:
            expected_accessor, rendered_smoke_user = _assert_iris_jwt_mount(
                cluster,
                user_policy_name=iris_smoke_task_user_policy_name(cluster),
                user_path_suffix="smoke/*",
                team_group="smoke",
                team_policy=TASK_TEAM_SMOKE_POLICY,
            )
            assert f"k8s-{cluster}" not in jwt_backends
            assert f"iris-spoke-{cluster}" not in policies
            assert f"finelog-spoke-{cluster}" not in policies
            assert iris_task_user_policy_name(cluster) not in policies
            assert f"{TASK_TEAM_RESEARCH_POLICY}-{cluster}" not in identity_groups
            assert (expected_accessor, "research") not in group_aliases
            assert (
                f'path "secret/data/tasks/users/{{{{identity.entity.aliases.{expected_accessor}.name}}}}/*"'
                not in rendered_smoke_user
            )

    return pulumi.Output.all(
        *(_p.id for _p in stack.policies.values()),
        *(_r.id for _r in stack.primary_k8s_roles.values()),
        *(_r.id for _r in stack.spoke_jwt_roles.values()),
        *(_r.id for _r in stack.iris_jwt_roles.values()),
        *(_g.id for _g in stack.iris_jwt_groups.values()),
        *(_a.id for _a in stack.iris_jwt_group_aliases.values()),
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
            assert inputs["allowWildcardCertificates"] is False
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

        oidc_keys = {r.inputs["name"]: r.inputs for r in mocks.resources if r.typ == "vault:identity/oidcKey:OidcKey"}
        assert set(oidc_keys["coreweave"]["allowedClientIds"]) == {spec.client_id for spec in CW_OIDC_ROLES}
        assert "*" not in oidc_keys["coreweave"]["allowedClientIds"]

    return pulumi.Output.all(
        stack.cw_oidc_key.id,
        *(_r.id for _r in stack.pki_roles.values()),
    ).apply(_assert_pki_roles)


def test_primary_cluster_threads_into_spoke_roles_and_spokes_parser_validates_booleans() -> None:
    role_names = {spec.role_name: spec.policy for spec in build_primary_k8s_roles("cw-alt-01a")}
    assert role_names["iris-spoke-cw-alt-01a"] == "iris-spoke-cw-alt-01a"
    assert role_names["finelog-spoke-cw-alt-01a"] == "finelog-spoke-cw-alt-01a"

    with pytest.raises(ValueError, match="enableFinelog"):
        parse_spokes_config(
            [{"name": "cw-rno2a", "oidcIssuer": "https://oidc.example.com/id/1", "enableFinelog": "false"}]
        )


@pytest.mark.parametrize(
    ("primary_cluster", "spokes", "smoke_clusters", "duplicate"),
    [
        (
            "cw-us-east-02a",
            (SpokeClusterSpec("cw-rno2a", "https://oidc.example.com/id/1"),),
            (SmokeClusterSpec("cw-us-east-02a"),),
            "cw-us-east-02a",
        ),
        (
            "cw-us-east-02a",
            (SpokeClusterSpec("cw-rno2a", "https://oidc.example.com/id/1"),),
            (SmokeClusterSpec("cw-rno2a"),),
            "cw-rno2a",
        ),
        (
            "cw-us-east-02a",
            (),
            (SmokeClusterSpec("cw-us-west-04a"), SmokeClusterSpec("cw-us-west-04a")),
            "cw-us-west-04a",
        ),
        (
            "cw-us-east-02a",
            (
                SpokeClusterSpec("cw-rno2a", "https://oidc.example.com/id/1"),
                SpokeClusterSpec("cw-rno2a", "https://oidc.example.com/id/2"),
            ),
            (),
            "cw-rno2a",
        ),
    ],
)
def test_openbao_config_args_reject_duplicate_cluster_names(
    primary_cluster: str,
    spokes: tuple[SpokeClusterSpec, ...],
    smoke_clusters: tuple[SmokeClusterSpec, ...],
    duplicate: str,
) -> None:
    with pytest.raises(ValueError, match=f"duplicate cluster name.*{duplicate}"):
        OpenBaoConfigStackArgs(
            openbao_public_url=OPENBAO_PUBLIC_URL,
            operator_emails=("operator@openathena.ai",),
            spokes=spokes,
            smoke_clusters=smoke_clusters,
            primary_cluster=primary_cluster,
        )


def test_smoke_clusters_parser_rejects_spoke_oidc_settings() -> None:
    with pytest.raises(ValueError, match=r"unsupported keys.*oidcIssuer"):
        parse_smoke_clusters_config(
            [{"name": "cw-us-west-04a", "oidcIssuer": "https://oidc.cks.coreweave.com/id/example"}]
        )
