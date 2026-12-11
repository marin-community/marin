# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CoreWeave AI Object Storage data buckets."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import pulumi
import pulumi_coreweave as coreweave
from rigging.filesystem.cluster_config import DataConfig, StoreType

from iac.buckets.lifecycle import expiration_rules

HERO_CHECKPOINT_PREFIX = "marin/grug/hero-"
PROTECTED_HERO_BUCKET = "marin-us-east-02a"
CHECKPOINT_DELETE_ACTIONS = ("s3:DeleteObject", "s3:DeleteObjectVersion")
COREWEAVE_ORGANIZATION_ID = "208261"
COREWEAVE_MULTIPART_ABORT_RULE_ID = "marin-abort-incomplete-mpu"
COREWEAVE_MULTIPART_EXPIRATION = 7

# Dedicated CoreWeave S3 bucket holding Pulumi stack state. Workload OIDC roles minted by OpenBao
# (`infra/control-plane/openbao/bootstrap.sh`) and Belay must be explicitly denied because CoreWeave's
# org-wide `admin-use-bucket-go-fast` policy otherwise grants broad S3 access to every org principal.
COREWEAVE_PRIMARY_ZONE = "US-EAST-02A"
IAC_STATE_BUCKET = "marin-iac-state"
IAC_STATE_BUCKET_ZONE = COREWEAVE_PRIMARY_ZONE
OOD_EVALS_BUCKET = "marin-ood-evals"
OOD_EVALS_BUCKET_ZONE = COREWEAVE_PRIMARY_ZONE
OOD_EVALS_OIDC_ROLE = "cw-ood-evals"
OPENBAO_OIDC_ISSUER = "https://openbao.oa.dev/v1/identity/oidc"
OPENBAO_OIDC_ORG_POLICY_PRINCIPAL = f"role/{OPENBAO_OIDC_ISSUER}:*"
OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL = f"arn:aws:iam::{COREWEAVE_ORGANIZATION_ID}:{OPENBAO_OIDC_ORG_POLICY_PRINCIPAL}"
OPENBAO_OIDC_ROLE_CLAIM = f"oidc:{COREWEAVE_ORGANIZATION_ID}:cw_role"
OPENBAO_OIDC_HUMAN_ROLE_CLAIM = f"oidc:{COREWEAVE_ORGANIZATION_ID}:role"
# CoreWeave evaluates bucket-policy changes and cwobject access-policy changes against organization policies only.
# Deny these for all OpenBao OIDC principals so no workload or human OIDC token can weaken marin-ood-evals's denies.
OOD_EVALS_DENIED_BUCKET_MANAGEMENT_ACTIONS = (
    "s3:DeleteBucket",
    "s3:DeleteBucketPolicy",
    "s3:PutBucketPolicy",
    "s3:PutBucketVersioning",
)
OOD_EVALS_DENIED_ORG_POLICY_ACTIONS = (
    "cwobject:DeleteAccessPolicy",
    "cwobject:EnsureAccessPolicy",
)
IAC_STATE_DENIED_OIDC_ROLES = (
    "cw-task-user",
    "cw-task-belay",
    OOD_EVALS_OIDC_ROLE,
    "cw-iris-hub",
    "cw-iris-spoke",
    "cw-finelog-hub",
    "cw-finelog-spoke",
    "cw-openbao-backup",
)

# Marin Belay's dedicated CoreWeave user. Iris attaches the submitter's keys to every CoreWeave job, so this
# principal's access bounds what Belay runs (including agent-written code) can read and write. The organization
# access policy below grants that access, but `admin-use-bucket-go-fast` grants every principal far more, so the bounds
# are explicit denies (which override any allow): per-bucket data denies in every bucket policy, and a management deny
# in the Belay organization policy. Rotating the Belay key needs that management deny lifted temporarily.
BELAY_USER_ID = "unAfPLe6TaiRmJsewaUog"
BELAY_PRINCIPAL = f"coreweave/{BELAY_USER_ID}"
BELAY_BUCKET_POLICY_PRINCIPAL = f"arn:aws:iam::{COREWEAVE_ORGANIZATION_ID}:coreweave/{BELAY_USER_ID}"
BELAY_BUCKET = "marin-us-east-02a"
BELAY_RUN_ROOT = "marin/tmp/ttl=30d/belay"
BELAY_RUN_PREFIX = f"{BELAY_BUCKET}/{BELAY_RUN_ROOT}/*"
BELAY_WRITE_ACTIONS = (
    "s3:PutObject",
    "s3:DeleteObject",
    "s3:AbortMultipartUpload",
    "s3:ListMultipartUploadParts",
)
BELAY_READ_ACTION = "s3:GetObject"
BELAY_LIST_ACTION = "s3:ListBucket"
BELAY_OBJECT_ACTIONS = (BELAY_READ_ACTION, *BELAY_WRITE_ACTIONS)
# Account and bucket management actions that the organization-wide `admin-use-bucket-go-fast` access policy (managed
# in the console, not here) grants every principal. Bucket policies cannot deny the `cwobject:` control-plane actions
# (access keys, organization access policies, audit logging), and CoreWeave evaluates bucket-policy changes against
# organization policies only, so the Belay organization policy denies them all.
BELAY_DENIED_MANAGEMENT_ACTIONS = (
    "s3:CreateBucket",
    "s3:DeleteBucket",
    "s3:DeleteBucketPolicy",
    "s3:DeleteBucketTagging",
    "s3:DeleteLifecycleConfiguration",
    "s3:DeleteObjectTagging",
    "s3:DeleteObjectVersion",
    "s3:PutBucketCORS",
    "s3:PutBucketPolicy",
    "s3:PutBucketTagging",
    "s3:PutBucketVersioning",
    "s3:PutLifecycleConfiguration",
    "s3:PutObjectTagging",
    "cwobject:CreateAccessKey",
    "cwobject:CreateAccessKeyOIDC",
    "cwobject:CreateAccessKeySAML",
    "cwobject:DeleteAccessPolicy",
    "cwobject:DisableBucketAuditLogging",
    "cwobject:DisableBucketAuditLoggingDefault",
    "cwobject:DisableControlPlaneAuditLogging",
    "cwobject:EnableBucketAuditLogging",
    "cwobject:EnableBucketAuditLoggingDefault",
    "cwobject:EnableControlPlaneAuditLogging",
    "cwobject:EnsureAccessPolicy",
    "cwobject:RevokeAccessKeyByAccessKey",
    "cwobject:RevokeAccessKeysByPrincipal",
    "cwobject:UpdateAccessKeyStatus",
)
BELAY_READ_PREFIXES = (
    f"{BELAY_BUCKET}/marin/datakit/hero_tok/*",
    f"{BELAY_BUCKET}/marin/paloma/*",
    f"{BELAY_BUCKET}/marin/uncheatable_eval/*",
    # The tokenizer every run stages through mirror://tokenizers/ (levanter.tokenizers).
    f"{BELAY_BUCKET}/marin/tokenizers/*",
    # The shared JAX compilation cache (iris.runtime.jax_init), read-only: a Belay run reuses compiled programs but
    # cannot write entries other runs would load.
    f"{BELAY_BUCKET}/marin/compilation-cache/*",
)


def coreweave_bucket_policy(bucket_name: str, temp_bucket: str) -> str:
    """Return organization access, protecting hero checkpoints in the 02a bucket and bounding Belay."""
    statements: list[dict[str, object]] = [
        {
            "Sid": "AllowOrganizationS3Access",
            "Effect": "Allow",
            "Principal": {"CW": "*"},
            "Action": ["s3:*"],
            "Resource": [
                f"arn:aws:s3:::{bucket_name}",
                f"arn:aws:s3:::{bucket_name}/*",
            ],
            "Condition": {
                "StringEquals": {
                    "cw:PrincipalOrgID": [COREWEAVE_ORGANIZATION_ID],
                }
            },
        }
    ]
    if bucket_name == PROTECTED_HERO_BUCKET:
        statements.append(
            {
                "Sid": "DenyHeroCheckpointDeletion",
                "Effect": "Deny",
                "Principal": {"CW": "*"},
                "Action": list(CHECKPOINT_DELETE_ACTIONS),
                "Resource": f"arn:aws:s3:::{bucket_name}/{HERO_CHECKPOINT_PREFIX}*",
            }
        )
    statements.extend(belay_bucket_denies(bucket_name, temp_bucket))
    return json.dumps(
        {
            "Version": "2012-10-17",
            "Statement": statements,
        },
        sort_keys=True,
    )


def coreweave_temp_bucket(data_config: DataConfig) -> str:
    store = data_config.stores.get(StoreType.COREWEAVE)
    if store is None or store.temp_bucket is None:
        raise ValueError("the CoreWeave data config has no temp_bucket")
    return store.temp_bucket.name


def belay_temp_checkpoint_prefixes(temp_bucket: str) -> list[str]:
    """Temporary checkpoints of Belay runs: the backend's scratch bucket, plus the run's own bucket for Belay
    code branches that predate the shared CoreWeave scratch bucket (#10221)."""
    return [
        f"{bucket}/tmp/ttl=14d/checkpoints-temp/{BELAY_BUCKET}/{BELAY_RUN_ROOT}/*"
        for bucket in dict.fromkeys((temp_bucket, BELAY_BUCKET))
    ]


@dataclass(frozen=True)
class BelayGrants:
    """Everything Belay may do, as bucket names and `bucket/prefix*` object patterns."""

    list_buckets: tuple[str, ...]
    read_prefixes: tuple[str, ...]
    write_prefixes: tuple[str, ...]


def belay_grants(temp_bucket: str) -> BelayGrants:
    """Belay may list its buckets, read training and eval data and profiles, and write only its own runs."""
    return BelayGrants(
        list_buckets=tuple(dict.fromkeys((BELAY_BUCKET, temp_bucket))),
        read_prefixes=(
            *BELAY_READ_PREFIXES,
            f"{temp_bucket}/tmp/ttl=30d/xprof/*",
            # The shared XLA autotune cache (iris.runtime.jax_init), read-only for the same reason.
            f"{temp_bucket}/tmp/ttl=30d/xla-per-fusion-autotune/*",
        ),
        write_prefixes=(BELAY_RUN_PREFIX, *belay_temp_checkpoint_prefixes(temp_bucket)),
    )


def belay_policy_statements(temp_bucket: str) -> list[coreweave.ObjectStorageOrganizationAccessPolicyStatementArgs]:
    grants = belay_grants(temp_bucket)
    return [
        coreweave.ObjectStorageOrganizationAccessPolicyStatementArgs(
            name="belay-list-buckets",
            effect="Allow",
            actions=[BELAY_LIST_ACTION],
            resources=list(grants.list_buckets),
            principals=[BELAY_PRINCIPAL],
        ),
        coreweave.ObjectStorageOrganizationAccessPolicyStatementArgs(
            name="belay-read-data",
            effect="Allow",
            actions=[BELAY_READ_ACTION],
            resources=list(grants.read_prefixes),
            principals=[BELAY_PRINCIPAL],
        ),
        coreweave.ObjectStorageOrganizationAccessPolicyStatementArgs(
            name="belay-write-runs",
            effect="Allow",
            actions=list(BELAY_OBJECT_ACTIONS),
            resources=list(grants.write_prefixes),
            principals=[BELAY_PRINCIPAL],
        ),
        coreweave.ObjectStorageOrganizationAccessPolicyStatementArgs(
            name="belay-deny-management",
            effect="Deny",
            actions=list(BELAY_DENIED_MANAGEMENT_ACTIONS),
            resources=["*"],
            principals=[BELAY_PRINCIPAL],
        ),
    ]


def _object_arns_in(bucket_name: str, prefixes: Iterable[str]) -> list[str]:
    return [f"arn:aws:s3:::{p}" for p in prefixes if p.split("/", 1)[0] == bucket_name]


def _belay_deny(sid: str, **fields: list[str] | str) -> dict:
    return {"Sid": sid, "Effect": "Deny", "Principal": {"CW": [BELAY_BUCKET_POLICY_PRINCIPAL]}, **fields}


def belay_bucket_denies(bucket_name: str, temp_bucket: str) -> list[dict]:
    """Deny Belay everything in `bucket_name` beyond its grants: other actions, writes outside its runs, reads outside
    its data, and listing buckets it has no reason to list."""
    grants = belay_grants(temp_bucket)
    bucket_arn = f"arn:aws:s3:::{bucket_name}"
    objects_arn = f"{bucket_arn}/*"
    writable = _object_arns_in(bucket_name, grants.write_prefixes)
    readable = _object_arns_in(bucket_name, (*grants.read_prefixes, *grants.write_prefixes))
    allowed_actions = [BELAY_LIST_ACTION] if bucket_name in grants.list_buckets else []
    allowed_actions.extend(BELAY_OBJECT_ACTIONS)
    return [
        _belay_deny(
            "BelayDenyOtherActions",
            NotAction=allowed_actions,
            Resource=[bucket_arn, objects_arn],
        ),
        _belay_deny(
            "BelayDenyWritesOutsideRuns",
            Action=list(BELAY_WRITE_ACTIONS),
            **({"NotResource": writable} if writable else {"Resource": objects_arn}),
        ),
        _belay_deny(
            "BelayDenyReadsOutsideData",
            Action=[BELAY_READ_ACTION],
            **({"NotResource": readable} if readable else {"Resource": objects_arn}),
        ),
    ]


class CoreweaveDataBuckets(pulumi.ComponentResource):
    """Create CoreWeave buckets and their complete lifecycle configurations."""

    def __init__(
        self,
        name: str,
        *,
        data_config: DataConfig,
        lifecycle_config: DataConfig,
        coreweave_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:buckets:CoreweaveDataBuckets", name, None, opts)
        lifecycle_rules = [
            coreweave.ObjectStorageBucketLifecycleConfigurationRuleArgs(
                id=COREWEAVE_MULTIPART_ABORT_RULE_ID,
                status="Enabled",
                filter=coreweave.ObjectStorageBucketLifecycleConfigurationRuleFilterArgs(prefix=""),
                abort_incomplete_multipart_upload=(
                    coreweave.ObjectStorageBucketLifecycleConfigurationRuleAbortIncompleteMultipartUploadArgs(
                        days_after_initiation=COREWEAVE_MULTIPART_EXPIRATION
                    )
                ),
            )
        ]
        lifecycle_rules.extend(
            coreweave.ObjectStorageBucketLifecycleConfigurationRuleArgs(
                id=rule.id,
                status="Enabled",
                filter=coreweave.ObjectStorageBucketLifecycleConfigurationRuleFilterArgs(prefix=rule.prefix),
                expiration=coreweave.ObjectStorageBucketLifecycleConfigurationRuleExpirationArgs(days=rule.days),
            )
            for rule in expiration_rules(lifecycle_config)
        )
        temp_bucket = coreweave_temp_bucket(data_config)
        for bucket in sorted(data_config.buckets.values(), key=lambda spec: spec.name):
            if bucket.store is not StoreType.COREWEAVE:
                continue
            if bucket.signing_region is None:
                raise ValueError(f"CoreWeave bucket {bucket.name!r} has no signing region")

            resource = coreweave.ObjectStorageBucket(
                f"bucket-{bucket.name}",
                name=bucket.name,
                zone=bucket.signing_region,
                opts=pulumi.ResourceOptions(
                    parent=self,
                    provider=coreweave_provider,
                    protect=True,
                    retain_on_delete=True,
                ),
            )

            coreweave.ObjectStorageBucketLifecycleConfiguration(
                f"lifecycle-{bucket.name}",
                bucket=resource.name,
                rules=lifecycle_rules,
                opts=pulumi.ResourceOptions(
                    parent=self,
                    provider=coreweave_provider,
                    protect=True,
                    retain_on_delete=True,
                ),
            )

            coreweave.ObjectStorageBucketPolicy(
                f"policy-{bucket.name}",
                bucket=resource.name,
                policy=resource.name.apply(lambda name: coreweave_bucket_policy(name, temp_bucket)),
                opts=pulumi.ResourceOptions(
                    parent=self,
                    provider=coreweave_provider,
                    protect=True,
                    retain_on_delete=True,
                ),
            )
        coreweave.ObjectStorageOrganizationAccessPolicy(
            "policy-belay",
            name="marin-belay",
            statements=belay_policy_statements(temp_bucket),
            opts=pulumi.ResourceOptions(parent=self, provider=coreweave_provider),
        )
        self.register_outputs({})


def coreweave_iac_state_bucket_policy(bucket_name: str = IAC_STATE_BUCKET) -> str:
    """Return the Pulumi state bucket policy, explicitly denying workload OIDC roles and Belay."""
    bucket_arn = f"arn:aws:s3:::{bucket_name}"
    objects_arn = f"{bucket_arn}/*"
    statements = [
        {
            "Sid": "AllowOrganizationS3Access",
            "Effect": "Allow",
            "Principal": {"CW": "*"},
            "Action": ["s3:*"],
            "Resource": [bucket_arn, objects_arn],
            "Condition": {
                "StringEquals": {
                    "cw:PrincipalOrgID": [COREWEAVE_ORGANIZATION_ID],
                }
            },
        },
        {
            "Sid": "DenyWorkloadOidcIacState",
            "Effect": "Deny",
            "Principal": {"CW": [OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL]},
            "Action": ["s3:*"],
            "Resource": [bucket_arn, objects_arn],
            "Condition": {
                "StringEquals": {
                    OPENBAO_OIDC_ROLE_CLAIM: list(IAC_STATE_DENIED_OIDC_ROLES),
                }
            },
        },
        {
            "Sid": "DenyBelayIacState",
            "Effect": "Deny",
            "Principal": {"CW": [BELAY_BUCKET_POLICY_PRINCIPAL]},
            "Action": ["s3:*"],
            "Resource": [bucket_arn, objects_arn],
        },
    ]
    return json.dumps(
        {
            "Version": "2012-10-17",
            "Statement": statements,
        },
        sort_keys=True,
    )


def coreweave_ood_evals_bucket_policy(bucket_name: str = OOD_EVALS_BUCKET) -> str:
    """Return the OOD evaluation bucket policy, denying Belay, human OIDC, and non-OOD workload OIDC roles."""
    bucket_arn = f"arn:aws:s3:::{bucket_name}"
    objects_arn = f"{bucket_arn}/*"
    statements = [
        {
            "Sid": "AllowOrganizationS3Access",
            "Effect": "Allow",
            "Principal": {"CW": "*"},
            "Action": ["s3:*"],
            "Resource": [bucket_arn, objects_arn],
            "Condition": {
                "StringEquals": {
                    "cw:PrincipalOrgID": [COREWEAVE_ORGANIZATION_ID],
                }
            },
        },
        {
            "Sid": "DenyNonOodOidcRoles",
            "Effect": "Deny",
            "Principal": {"CW": [OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL]},
            "Action": ["s3:*"],
            "Resource": [bucket_arn, objects_arn],
            "Condition": {
                "StringNotEquals": {
                    OPENBAO_OIDC_ROLE_CLAIM: [OOD_EVALS_OIDC_ROLE],
                }
            },
        },
        {
            "Sid": "DenyHumanOidcOodEvals",
            "Effect": "Deny",
            "Principal": {"CW": [OPENBAO_OIDC_BUCKET_POLICY_PRINCIPAL]},
            "Action": ["s3:*"],
            "Resource": [bucket_arn, objects_arn],
            "Condition": {
                "StringEquals": {
                    OPENBAO_OIDC_HUMAN_ROLE_CLAIM: ["human"],
                }
            },
        },
        {
            "Sid": "DenyBelayOodEvals",
            "Effect": "Deny",
            "Principal": {"CW": [BELAY_BUCKET_POLICY_PRINCIPAL]},
            "Action": ["s3:*"],
            "Resource": [bucket_arn, objects_arn],
        },
    ]
    return json.dumps(
        {
            "Version": "2012-10-17",
            "Statement": statements,
        },
        sort_keys=True,
    )


@dataclass(frozen=True)
class _ProtectedBucketResources:
    bucket: coreweave.ObjectStorageBucket
    versioning: coreweave.ObjectStorageBucketVersioning
    policy: coreweave.ObjectStorageBucketPolicy


def _provision_protected_versioned_bucket(
    parent: pulumi.ComponentResource,
    *,
    coreweave_provider: pulumi.ProviderResource,
    bucket_name: str,
    zone: str,
    policy_fn: Callable[[str], str],
) -> _ProtectedBucketResources:
    protected_opts = pulumi.ResourceOptions(
        parent=parent,
        provider=coreweave_provider,
        protect=True,
        retain_on_delete=True,
    )
    bucket = coreweave.ObjectStorageBucket(
        f"bucket-{bucket_name}",
        name=bucket_name,
        zone=zone,
        opts=protected_opts,
    )
    versioning = coreweave.ObjectStorageBucketVersioning(
        f"versioning-{bucket_name}",
        bucket=bucket.name,
        versioning_configuration=coreweave.ObjectStorageBucketVersioningVersioningConfigurationArgs(
            status="Enabled",
        ),
        opts=protected_opts,
    )
    policy = coreweave.ObjectStorageBucketPolicy(
        f"policy-{bucket_name}",
        bucket=bucket.name,
        policy=bucket.name.apply(policy_fn),
        opts=protected_opts,
    )
    return _ProtectedBucketResources(bucket=bucket, versioning=versioning, policy=policy)


class CoreweaveIacStateBucket(pulumi.ComponentResource):
    """Manage the protected, versioned CoreWeave S3 bucket that stores Pulumi state."""

    def __init__(
        self,
        name: str,
        *,
        coreweave_provider: pulumi.ProviderResource,
        bucket_name: str = IAC_STATE_BUCKET,
        zone: str = IAC_STATE_BUCKET_ZONE,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:buckets:CoreweaveIacStateBucket", name, None, opts)
        resources = _provision_protected_versioned_bucket(
            self,
            coreweave_provider=coreweave_provider,
            bucket_name=bucket_name,
            zone=zone,
            policy_fn=coreweave_iac_state_bucket_policy,
        )
        self.bucket = resources.bucket
        self.versioning = resources.versioning
        self.policy = resources.policy
        self.register_outputs({"bucket": self.bucket.name})


def ood_evals_org_policy_statements(
    bucket_name: str = OOD_EVALS_BUCKET,
) -> list[coreweave.ObjectStorageOrganizationAccessPolicyStatementArgs]:
    """Deny OpenBao OIDC principals from rewriting or deleting ``marin-ood-evals`` policies."""
    return [
        coreweave.ObjectStorageOrganizationAccessPolicyStatementArgs(
            name="ood-evals-deny-bucket-policy-management",
            effect="Deny",
            actions=list(OOD_EVALS_DENIED_BUCKET_MANAGEMENT_ACTIONS),
            resources=[bucket_name],
            principals=[OPENBAO_OIDC_ORG_POLICY_PRINCIPAL],
        ),
        coreweave.ObjectStorageOrganizationAccessPolicyStatementArgs(
            name="ood-evals-deny-org-policy-management",
            effect="Deny",
            actions=list(OOD_EVALS_DENIED_ORG_POLICY_ACTIONS),
            resources=["*"],
            principals=[OPENBAO_OIDC_ORG_POLICY_PRINCIPAL],
        ),
    ]


class CoreweaveOodEvalsBucket(pulumi.ComponentResource):
    """Manage the protected, versioned CoreWeave S3 bucket that stores OOD evaluation data and results."""

    def __init__(
        self,
        name: str,
        *,
        coreweave_provider: pulumi.ProviderResource,
        bucket_name: str = OOD_EVALS_BUCKET,
        zone: str = OOD_EVALS_BUCKET_ZONE,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:buckets:CoreweaveOodEvalsBucket", name, None, opts)
        resources = _provision_protected_versioned_bucket(
            self,
            coreweave_provider=coreweave_provider,
            bucket_name=bucket_name,
            zone=zone,
            policy_fn=coreweave_ood_evals_bucket_policy,
        )
        self.bucket = resources.bucket
        self.versioning = resources.versioning
        self.policy = resources.policy
        self.org_policy = coreweave.ObjectStorageOrganizationAccessPolicy(
            f"org-policy-{bucket_name}",
            name=f"{bucket_name}-protect",
            statements=ood_evals_org_policy_statements(bucket_name),
            opts=pulumi.ResourceOptions(
                parent=self,
                provider=coreweave_provider,
                protect=True,
                retain_on_delete=True,
            ),
        )
        self.register_outputs({"bucket": self.bucket.name})
