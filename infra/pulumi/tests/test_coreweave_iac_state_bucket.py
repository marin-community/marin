# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the CoreWeave Pulumi state bucket declaration and restrictive bucket policy."""

import json
from collections.abc import Callable
from fnmatch import fnmatch
from typing import Any

import pulumi
import pulumi_coreweave as coreweave
import pytest
from iac.buckets.coreweave import (
    BELAY_BUCKET_POLICY_PRINCIPAL,
    COREWEAVE_ORGANIZATION_ID,
    IAC_STATE_BUCKET,
    IAC_STATE_BUCKET_ZONE,
    OOD_EVALS_BUCKET,
    OOD_EVALS_BUCKET_ZONE,
    OOD_EVALS_OIDC_ROLE,
    OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL,
    OPENBAO_OIDC_HUMAN_ROLE_CLAIM,
    OPENBAO_OIDC_ORG_POLICY_PRINCIPAL,
    OPENBAO_OIDC_ROLE_CLAIM,
    CoreweaveIacStateBucket,
    CoreweaveOodEvalsBucket,
    coreweave_iac_state_bucket_policy,
    coreweave_ood_evals_bucket_policy,
    ood_evals_org_policy_statements,
)
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks

EXPECTED_DENIED_WORKLOAD_ROLES = (
    "cw-task-user",
    "cw-task-belay",
    OOD_EVALS_OIDC_ROLE,
    "cw-iris-hub",
    "cw-iris-spoke",
    "cw-finelog-hub",
    "cw-finelog-spoke",
    "cw-openbao-backup",
)


class _RecordingMocks(Mocks):
    def __init__(self) -> None:
        self.resources: list[MockResourceArgs] = []

    def new_resource(self, args: MockResourceArgs) -> tuple[str | None, dict[Any, Any]]:
        self.resources.append(args)
        return f"{args.name}-id", dict(args.inputs)

    def call(self, args: MockCallArgs) -> tuple[dict[Any, Any], list[tuple[str, str]] | None]:
        return {}, []


def _matches_any(patterns: str | list[str], value: str) -> bool:
    pattern_list = [patterns] if isinstance(patterns, str) else patterns
    return any(fnmatch(value, pattern) for pattern in pattern_list)


def _statement_matches(
    statement: dict[str, Any],
    *,
    principal: str,
    action: str,
    resource: str,
    claims: dict[str, str],
) -> bool:
    cw_principal = statement["Principal"]["CW"]
    if not _matches_any(cw_principal, principal):
        return False
    if not _matches_any(statement["Action"], action):
        return False
    if not _matches_any(statement["Resource"], resource):
        return False
    for operator, conditions in statement.get("Condition", {}).items():
        if operator not in ("StringEquals", "StringNotEquals"):
            raise AssertionError(f"unexpected condition operator: {operator}")
        for key, expected in conditions.items():
            actual = claims.get(key)
            expected_values = [expected] if isinstance(expected, str) else expected
            if operator == "StringEquals":
                if actual is None or actual not in expected_values:
                    return False
            elif actual is not None and actual in expected_values:
                return False
    return True


def _is_explicitly_denied(
    policy_json: str,
    *,
    principal: str,
    action: str,
    resource: str,
    claims: dict[str, str],
) -> bool:
    statements = json.loads(policy_json)["Statement"]
    return any(
        statement["Effect"] == "Deny"
        and _statement_matches(statement, principal=principal, action=action, resource=resource, claims=claims)
        for statement in statements
    )


def _is_allowed(
    policy_json: str,
    *,
    principal: str,
    action: str,
    resource: str,
    claims: dict[str, str],
) -> bool:
    if _is_explicitly_denied(policy_json, principal=principal, action=action, resource=resource, claims=claims):
        return False
    statements = json.loads(policy_json)["Statement"]
    return any(
        statement["Effect"] == "Allow"
        and _statement_matches(statement, principal=principal, action=action, resource=resource, claims=claims)
        for statement in statements
    )


def test_iac_state_bucket_policy_denies_workloads_and_belay_while_allowing_operators() -> None:
    policy = coreweave_iac_state_bucket_policy(IAC_STATE_BUCKET)
    bucket_arn = f"arn:aws:s3:::{IAC_STATE_BUCKET}"
    state_object_arn = f"{bucket_arn}/.pulumi/stacks/marin-control-plane/cw-us-east-02a.json"
    oidc_principal = OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL.removesuffix("*") + "entity-123"

    for role in EXPECTED_DENIED_WORKLOAD_ROLES:
        claims = {
            "cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID,
            OPENBAO_OIDC_ROLE_CLAIM: role,
        }
        assert _is_explicitly_denied(
            policy,
            principal=oidc_principal,
            action="s3:ListBucket",
            resource=bucket_arn,
            claims=claims,
        )
        for action in ("s3:GetObject", "s3:PutObject", "s3:DeleteObject"):
            assert _is_explicitly_denied(
                policy,
                principal=oidc_principal,
                action=action,
                resource=state_object_arn,
                claims=claims,
            )

    belay_claims = {"cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID}
    assert _is_explicitly_denied(
        policy,
        principal=BELAY_BUCKET_POLICY_PRINCIPAL,
        action="s3:ListBucket",
        resource=bucket_arn,
        claims=belay_claims,
    )
    assert _is_explicitly_denied(
        policy,
        principal=BELAY_BUCKET_POLICY_PRINCIPAL,
        action="s3:GetObject",
        resource=state_object_arn,
        claims=belay_claims,
    )

    operator_claims = {"cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID}
    assert _is_allowed(
        policy,
        principal=oidc_principal,
        action="s3:GetObject",
        resource=state_object_arn,
        claims=operator_claims,
    )
    assert _is_allowed(
        policy,
        principal=f"arn:aws:iam::{COREWEAVE_ORGANIZATION_ID}:coreweave/operator-user",
        action="s3:PutObject",
        resource=state_object_arn,
        claims=operator_claims,
    )


@pytest.mark.parametrize(
    ("component_cls", "component_name", "expected_bucket", "expected_zone", "policy_fn"),
    [
        (
            CoreweaveIacStateBucket,
            "iac-state",
            IAC_STATE_BUCKET,
            IAC_STATE_BUCKET_ZONE,
            coreweave_iac_state_bucket_policy,
        ),
        (
            CoreweaveOodEvalsBucket,
            "ood-evals",
            OOD_EVALS_BUCKET,
            OOD_EVALS_BUCKET_ZONE,
            coreweave_ood_evals_bucket_policy,
        ),
    ],
)
def test_protected_bucket_component_creates_versioned_bucket_and_policy(
    monkeypatch: pytest.MonkeyPatch,
    component_cls: type[CoreweaveIacStateBucket] | type[CoreweaveOodEvalsBucket],
    component_name: str,
    expected_bucket: str,
    expected_zone: str,
    policy_fn: Callable[[str], str],
) -> None:
    mocks = _RecordingMocks()
    options_by_name: dict[str, pulumi.ResourceOptions] = {}
    original_register = pulumi.resource.register_resource

    def _recording_register(res: Any, ty: str, name: str, *args: Any, **kwargs: Any) -> Any:
        opts = args[4] if len(args) > 4 else kwargs.get("opts")
        if isinstance(opts, pulumi.ResourceOptions):
            options_by_name[name] = opts
        return original_register(res, ty, name, *args, **kwargs)

    monkeypatch.setattr(pulumi.resource, "register_resource", _recording_register)

    @pulumi.runtime.test
    def _run() -> pulumi.Output[None]:
        pulumi.runtime.set_mocks(mocks, preview=False)
        provider = coreweave.Provider("cw-test", s3_endpoint="https://cwobject.com")
        component = component_cls(component_name, coreweave_provider=provider)

        def _assert_all(values: list[Any]) -> None:
            bucket_name, _versioning_id, policy_doc = values
            assert bucket_name == expected_bucket

            by_type = {r.typ: r for r in mocks.resources}
            bucket_res = by_type["coreweave:index/objectStorageBucket:ObjectStorageBucket"]
            versioning_res = by_type["coreweave:index/objectStorageBucketVersioning:ObjectStorageBucketVersioning"]
            policy_res = by_type["coreweave:index/objectStorageBucketPolicy:ObjectStorageBucketPolicy"]

            assert bucket_res.inputs["name"] == expected_bucket
            assert bucket_res.inputs["zone"] == expected_zone
            assert versioning_res.inputs["bucket"] == expected_bucket
            assert versioning_res.inputs["versioningConfiguration"] == {"status": "Enabled"}
            assert policy_res.inputs["bucket"] == expected_bucket
            assert policy_doc == policy_fn(expected_bucket)

            for resource_name in (bucket_res.name, versioning_res.name, policy_res.name):
                opts = options_by_name[resource_name]
                assert opts.protect is True
                assert opts.retain_on_delete is True

            if component_cls is CoreweaveOodEvalsBucket:
                org_policy_res = by_type[
                    "coreweave:index/objectStorageOrganizationAccessPolicy:ObjectStorageOrganizationAccessPolicy"
                ]
                assert org_policy_res.inputs["name"] == f"{expected_bucket}-protect"
                org_opts = options_by_name[org_policy_res.name]
                assert org_opts.protect is True
                assert org_opts.retain_on_delete is True

        return pulumi.Output.all(component.bucket.name, component.versioning.id, component.policy.policy).apply(
            _assert_all
        )

    _run()


def test_ood_evals_org_policy_denies_oidc_policy_tampering_without_blocking_token_exchange() -> None:
    statements = ood_evals_org_policy_statements(OOD_EVALS_BUCKET)
    denied_bucket_actions: set[str] = set()
    denied_wildcard_actions: set[str] = set()
    for statement in statements:
        assert statement.effect == "Deny"
        assert statement.principals == [OPENBAO_OIDC_ORG_POLICY_PRINCIPAL]
        assert isinstance(statement.resources, list)
        assert isinstance(statement.actions, list)
        actions = {str(action) for action in statement.actions}
        if OOD_EVALS_BUCKET in statement.resources:
            denied_bucket_actions.update(actions)
        if "*" in statement.resources:
            denied_wildcard_actions.update(actions)
    for action in ("s3:PutBucketPolicy", "s3:DeleteBucketPolicy", "s3:DeleteBucket", "s3:PutBucketVersioning"):
        assert action in denied_bucket_actions
    for action in ("cwobject:EnsureAccessPolicy", "cwobject:DeleteAccessPolicy"):
        assert action in denied_wildcard_actions
    all_denied = denied_bucket_actions | denied_wildcard_actions
    assert "cwobject:CreateAccessKeyOIDC" not in all_denied
    assert "s3:GetObject" not in all_denied
    assert "s3:PutObject" not in all_denied


def test_ood_evals_bucket_policy_denies_other_oidc_roles_and_belay() -> None:
    policy = coreweave_ood_evals_bucket_policy(OOD_EVALS_BUCKET)
    bucket_arn = f"arn:aws:s3:::{OOD_EVALS_BUCKET}"
    object_arn = f"{bucket_arn}/aa-lcr/run-1/summary.json"
    oidc_principal = OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL.removesuffix("*") + "entity-456"

    denied_roles = (
        *(role for role in EXPECTED_DENIED_WORKLOAD_ROLES if role != OOD_EVALS_OIDC_ROLE),
        "cw-future-role",
    )
    for role in denied_roles:
        claims = {
            "cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID,
            OPENBAO_OIDC_ROLE_CLAIM: role,
        }
        assert _is_explicitly_denied(
            policy,
            principal=oidc_principal,
            action="s3:ListBucket",
            resource=bucket_arn,
            claims=claims,
        )
        assert _is_explicitly_denied(
            policy,
            principal=oidc_principal,
            action="s3:GetObject",
            resource=object_arn,
            claims=claims,
        )

    human_oidc_claims = {
        "cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID,
        OPENBAO_OIDC_HUMAN_ROLE_CLAIM: "human",
    }
    assert _is_explicitly_denied(
        policy,
        principal=oidc_principal,
        action="s3:GetObject",
        resource=object_arn,
        claims=human_oidc_claims,
    )

    belay_claims = {"cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID}
    assert _is_explicitly_denied(
        policy,
        principal=BELAY_BUCKET_POLICY_PRINCIPAL,
        action="s3:GetObject",
        resource=object_arn,
        claims=belay_claims,
    )

    ood_claims = {
        "cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID,
        OPENBAO_OIDC_ROLE_CLAIM: OOD_EVALS_OIDC_ROLE,
    }
    for action, resource in (
        ("s3:ListBucket", bucket_arn),
        ("s3:GetObject", object_arn),
        ("s3:PutObject", object_arn),
    ):
        assert _is_allowed(
            policy,
            principal=oidc_principal,
            action=action,
            resource=resource,
            claims=ood_claims,
        )

    assert _is_allowed(
        policy,
        principal=f"arn:aws:iam::{COREWEAVE_ORGANIZATION_ID}:coreweave/operator-user",
        action="s3:PutObject",
        resource=object_arn,
        claims={"cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID},
    )
