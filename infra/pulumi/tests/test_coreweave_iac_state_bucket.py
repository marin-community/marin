# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the CoreWeave Pulumi state bucket declaration and restrictive bucket policy."""

import json
from fnmatch import fnmatch
from typing import Any

import pulumi
import pulumi_coreweave as coreweave
import pytest
from iac.buckets.coreweave import (
    BELAY_BUCKET_POLICY_PRINCIPAL,
    COREWEAVE_ORGANIZATION_ID,
    CW_OPERATOR_OIDC_ROLE,
    IAC_STATE_BUCKET,
    IAC_STATE_BUCKET_ZONE,
    OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL,
    OPENBAO_OIDC_ROLE_CLAIM,
    CoreweaveIacStateBucket,
    coreweave_bucket_policy,
    coreweave_iac_state_bucket_policy,
)
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks

EXPECTED_DENIED_NON_OPERATOR_ROLES = (
    "cw-human",
    "cw-task-user",
    "cw-task-belay",
    "cw-iris-hub",
    "cw-iris-spoke",
    "cw-finelog-hub",
    "cw-finelog-spoke",
    "cw-openbao-backup",
    "cw-unknown-future-role",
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
    if "Action" in statement:
        if not _matches_any(statement["Action"], action):
            return False
    elif "NotAction" in statement:
        if _matches_any(statement["NotAction"], action):
            return False
    if "Resource" in statement:
        if not _matches_any(statement["Resource"], resource):
            return False
    elif "NotResource" in statement:
        if _matches_any(statement["NotResource"], resource):
            return False
    for operator, conditions in statement.get("Condition", {}).items():
        if operator == "StringEquals":
            for key, expected in conditions.items():
                actual = claims.get(key)
                if actual is None:
                    return False
                expected_values = [expected] if isinstance(expected, str) else expected
                if actual not in expected_values:
                    return False
        elif operator == "StringNotEquals":
            for key, expected in conditions.items():
                actual = claims.get(key)
                expected_values = [expected] if isinstance(expected, str) else expected
                if actual is not None and actual in expected_values:
                    return False
        else:
            raise AssertionError(f"unexpected condition operator: {operator}")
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


def test_iac_state_bucket_policy_denies_non_operators_and_belay_while_allowing_operators() -> None:
    policy = coreweave_iac_state_bucket_policy(IAC_STATE_BUCKET)
    bucket_arn = f"arn:aws:s3:::{IAC_STATE_BUCKET}"
    state_object_arn = f"{bucket_arn}/.pulumi/stacks/marin-control-plane/cw-us-east-02a.json"
    oidc_principal = OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL.removesuffix("*") + "entity-123"

    for role in EXPECTED_DENIED_NON_OPERATOR_ROLES:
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

    # An OpenBao OIDC token missing a `cw_role` claim must also fail closed.
    unclaimed_oidc_claims = {"cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID}
    assert _is_explicitly_denied(
        policy,
        principal=oidc_principal,
        action="s3:GetObject",
        resource=state_object_arn,
        claims=unclaimed_oidc_claims,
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

    operator_oidc_claims = {
        "cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID,
        OPENBAO_OIDC_ROLE_CLAIM: CW_OPERATOR_OIDC_ROLE,
    }
    assert _is_allowed(
        policy,
        principal=oidc_principal,
        action="s3:GetObject",
        resource=state_object_arn,
        claims=operator_oidc_claims,
    )
    assert _is_allowed(
        policy,
        principal=oidc_principal,
        action="s3:PutObject",
        resource=state_object_arn,
        claims=operator_oidc_claims,
    )
    assert _is_allowed(
        policy,
        principal=f"arn:aws:iam::{COREWEAVE_ORGANIZATION_ID}:coreweave/operator-user",
        action="s3:PutObject",
        resource=state_object_arn,
        claims={"cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID},
    )


def test_data_bucket_policies_protect_ops_prefixes_while_preserving_user_data() -> None:
    east02_policy = coreweave_bucket_policy("marin-us-east-02a", "marin-us-east-08a")
    west04_policy = coreweave_bucket_policy("marin-us-west-04a", "marin-us-east-08a")
    oidc_principal = OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL.removesuffix("*") + "entity-123"

    def _claims(role: str | None) -> dict[str, str]:
        base = {"cw:PrincipalOrgID": COREWEAVE_ORGANIZATION_ID}
        if role is not None:
            base[OPENBAO_OIDC_ROLE_CLAIM] = role
        return base

    snapshot_arn = "arn:aws:s3:::marin-us-east-02a/openbao-snapshots/raft-2026-12-15.snap"
    for role in ("cw-human", "cw-task-user", "cw-iris-hub", "cw-finelog-hub", None):
        assert _is_explicitly_denied(
            east02_policy,
            principal=oidc_principal,
            action="s3:GetObject",
            resource=snapshot_arn,
            claims=_claims(role),
        )
    for role in ("cw-openbao-backup", CW_OPERATOR_OIDC_ROLE):
        assert _is_allowed(
            east02_policy,
            principal=oidc_principal,
            action="s3:PutObject",
            resource=snapshot_arn,
            claims=_claims(role),
        )

    iris_state_arn = "arn:aws:s3:::marin-us-east-02a/iris/marin-hub/state/controller-state/1/auth.sqlite3.zst"
    for role in ("cw-human", "cw-task-user", "cw-openbao-backup", "cw-finelog-hub", None):
        assert _is_explicitly_denied(
            east02_policy,
            principal=oidc_principal,
            action="s3:GetObject",
            resource=iris_state_arn,
            claims=_claims(role),
        )
    for role in ("cw-iris-hub", "cw-iris-spoke", CW_OPERATOR_OIDC_ROLE):
        assert _is_allowed(
            east02_policy,
            principal=oidc_principal,
            action="s3:PutObject",
            resource=iris_state_arn,
            claims=_claims(role),
        )

    finelog_arn = "arn:aws:s3:::marin-us-east-02a/finelog/marin-hub-v2/table/part-0.parquet"
    for role in ("cw-human", "cw-task-user", "cw-iris-hub", None):
        assert _is_explicitly_denied(
            east02_policy,
            principal=oidc_principal,
            action="s3:DeleteObject",
            resource=finelog_arn,
            claims=_claims(role),
        )
    for role in ("cw-finelog-hub", "cw-finelog-spoke", CW_OPERATOR_OIDC_ROLE):
        assert _is_allowed(
            east02_policy,
            principal=oidc_principal,
            action="s3:PutObject",
            resource=finelog_arn,
            claims=_claims(role),
        )

    # Normal user and task data paths + bucket listing stay allowed.
    user_data_arn = "arn:aws:s3:::marin-us-east-02a/marin/users/alice/checkpoint.bin"
    for role in ("cw-human", "cw-task-user"):
        assert _is_allowed(
            east02_policy,
            principal=oidc_principal,
            action="s3:PutObject",
            resource=user_data_arn,
            claims=_claims(role),
        )
        assert _is_allowed(
            east02_policy,
            principal=oidc_principal,
            action="s3:ListBucket",
            resource="arn:aws:s3:::marin-us-east-02a",
            claims=_claims(role),
        )

    smoke_state_arn = "arn:aws:s3:::marin-us-west-04a/iris/cw-us-west-04a/state/controller-state/1/auth.sqlite3.zst"
    for role in ("cw-human", "cw-task-user", None):
        assert _is_explicitly_denied(
            west04_policy,
            principal=oidc_principal,
            action="s3:GetObject",
            resource=smoke_state_arn,
            claims=_claims(role),
        )
    for role in ("cw-iris-spoke", CW_OPERATOR_OIDC_ROLE):
        assert _is_allowed(
            west04_policy,
            principal=oidc_principal,
            action="s3:PutObject",
            resource=smoke_state_arn,
            claims=_claims(role),
        )


def test_iac_state_bucket_component_creates_protected_versioned_bucket_and_policy(
    monkeypatch: pytest.MonkeyPatch,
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
        component = CoreweaveIacStateBucket("iac-state", coreweave_provider=provider)

        def _assert_all(values: list[Any]) -> None:
            bucket_name, _versioning_id, policy_doc = values
            assert bucket_name == IAC_STATE_BUCKET

            by_type = {r.typ: r for r in mocks.resources}
            bucket_res = by_type["coreweave:index/objectStorageBucket:ObjectStorageBucket"]
            versioning_res = by_type["coreweave:index/objectStorageBucketVersioning:ObjectStorageBucketVersioning"]
            policy_res = by_type["coreweave:index/objectStorageBucketPolicy:ObjectStorageBucketPolicy"]

            assert bucket_res.inputs["name"] == IAC_STATE_BUCKET
            assert bucket_res.inputs["zone"] == IAC_STATE_BUCKET_ZONE
            assert versioning_res.inputs["bucket"] == IAC_STATE_BUCKET
            assert versioning_res.inputs["versioningConfiguration"] == {"status": "Enabled"}
            assert policy_res.inputs["bucket"] == IAC_STATE_BUCKET
            assert policy_doc == coreweave_iac_state_bucket_policy(IAC_STATE_BUCKET)

            for resource_name in (bucket_res.name, versioning_res.name, policy_res.name):
                opts = options_by_name[resource_name]
                assert opts.protect is True
                assert opts.retain_on_delete is True

        return pulumi.Output.all(component.bucket.name, component.versioning.id, component.policy.policy).apply(
            _assert_all
        )

    _run()
