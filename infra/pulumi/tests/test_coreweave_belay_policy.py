# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from fnmatch import fnmatch

from iac.buckets.coreweave import (
    BELAY_BUCKET,
    BELAY_BUCKET_POLICY_PRINCIPAL,
    BELAY_RUN_ROOT,
    HERO_CHECKPOINT_PREFIX,
    PROTECTED_HERO_BUCKET,
    belay_policy_statements,
    coreweave_bucket_policy,
    coreweave_temp_bucket,
)
from rigging.filesystem.cluster_config import load_cluster_config, marin_temp_bucket, use_data_config

RUN = f"{BELAY_BUCKET}/{BELAY_RUN_ROOT}/runs/belay-X0001-control"


def allowed(statements, action: str, path: str) -> bool:
    return any(
        s.effect == "Allow" and action in s.actions and any(fnmatch(path, r) for r in s.resources) for s in statements
    )


def test_belay_can_write_where_training_actually_puts_its_temp_checkpoints() -> None:
    config = load_cluster_config("coreweave")
    statements = belay_policy_statements(coreweave_temp_bucket(config))
    with use_data_config(config):
        temp = marin_temp_bucket(14, f"checkpoints-temp/{RUN}/checkpoints", source_prefix=f"s3://{RUN}")
    assert allowed(statements, "s3:PutObject", temp.removeprefix("s3://") + "/step-100/manifest.ocdbt")
    assert allowed(statements, "s3:PutObject", f"{RUN}/final_eval_done.json")
    assert allowed(statements, "s3:GetObject", f"{BELAY_BUCKET}/marin/paloma/c4_en-hero-bpe-v16384/validation/shard")


def test_belay_cannot_touch_hero_checkpoints_or_other_runs() -> None:
    statements = belay_policy_statements(coreweave_temp_bucket(load_cluster_config("coreweave")))
    hero = f"{BELAY_BUCKET}/{HERO_CHECKPOINT_PREFIX}gradclip-step356k/checkpoints/step-366000/metadata.json"
    other_run = f"{BELAY_BUCKET}/marin/tmp/ttl=30d/someone-else/run/x"
    for action in ("s3:GetObject", "s3:PutObject", "s3:DeleteObject"):
        assert not allowed(statements, action, hero)
        assert not allowed(statements, action, other_run)
    assert not allowed(statements, "s3:PutObject", f"{BELAY_BUCKET}/marin/paloma/c4_en-hero-bpe-v16384/validation/shard")


def denied(bucket_policy: str, action: str, arn: str) -> bool:
    """Whether a Deny statement for the Belay principal matches; `arn` is a bucket or object ARN."""

    def matches(patterns, value):
        return any(fnmatch(value, p) for p in ([patterns] if isinstance(patterns, str) else patterns))

    for s in json.loads(bucket_policy)["Statement"]:
        if s["Effect"] != "Deny" or s["Principal"] != {"CW": [BELAY_BUCKET_POLICY_PRINCIPAL]}:
            continue
        action_hit = matches(s["Action"], action) if "Action" in s else not matches(s["NotAction"], action)
        resource_hit = matches(s["Resource"], arn) if "Resource" in s else not matches(s["NotResource"], arn)
        if action_hit and resource_hit:
            return True
    return False


def test_bucket_policies_deny_belay_everything_its_grants_do_not_cover() -> None:
    config = load_cluster_config("coreweave")
    temp_bucket = coreweave_temp_bucket(config)
    with use_data_config(config):
        temp = marin_temp_bucket(14, f"checkpoints-temp/{RUN}/checkpoints", source_prefix=f"s3://{RUN}")
    temp_object = temp.removeprefix("s3://") + "/step-100/manifest.ocdbt"

    def policy_for(path: str) -> str:
        return coreweave_bucket_policy(path.split("/", 1)[0], temp_bucket)

    def object_arn(path: str) -> str:
        return f"arn:aws:s3:::{path}"

    for path in (f"{RUN}/final_eval_done.json", temp_object):
        for action in ("s3:GetObject", "s3:PutObject", "s3:DeleteObject"):
            assert not denied(policy_for(path), action, object_arn(path))
    paloma = f"{BELAY_BUCKET}/marin/paloma/c4_en-hero-bpe-v16384/validation/shard"
    assert not denied(policy_for(paloma), "s3:GetObject", object_arn(paloma))
    assert denied(policy_for(paloma), "s3:PutObject", object_arn(paloma))
    assert not denied(policy_for(BELAY_BUCKET), "s3:ListBucket", f"arn:aws:s3:::{BELAY_BUCKET}")

    hero = f"{BELAY_BUCKET}/{HERO_CHECKPOINT_PREFIX}ctx65k-step372k/checkpoints/step-385500/metadata.json"
    other_run = f"{BELAY_BUCKET}/marin/tmp/ttl=1d/someone-else/run/x"
    old_hero_object = "hero-checkpoints/marin/grug/hero-main-step121638/checkpoints/step-1/metadata.json"
    for path in (hero, other_run, old_hero_object):
        for action in ("s3:GetObject", "s3:PutObject", "s3:DeleteObject"):
            assert denied(policy_for(path), action, object_arn(path))
    assert denied(policy_for(old_hero_object), "s3:ListBucket", "arn:aws:s3:::hero-checkpoints")
    assert denied(policy_for(BELAY_BUCKET), "s3:DeleteObjectVersion", object_arn(f"{RUN}/x"))


def test_belay_organization_policy_denies_account_and_policy_management() -> None:
    statements = belay_policy_statements(coreweave_temp_bucket(load_cluster_config("coreweave")))
    (deny,) = [s for s in statements if s.effect == "Deny"]
    assert deny.resources == ["*"]
    # CoreWeave evaluates bucket-policy changes against organization policies only, so only this deny can stop Belay
    # from rewriting a bucket policy to drop its bucket-level denies.
    for action in (
        "s3:PutBucketPolicy",
        "s3:DeleteBucketPolicy",
        "cwobject:EnsureAccessPolicy",
        "cwobject:DeleteAccessPolicy",
        "cwobject:CreateAccessKey",
    ):
        assert action in deny.actions
    granted = {a for s in statements if s.effect == "Allow" for a in s.actions}
    assert not granted & set(deny.actions)


def test_belay_runs_can_read_the_tokenizer_and_caches_but_not_write_the_caches() -> None:
    temp_bucket = coreweave_temp_bucket(load_cluster_config("coreweave"))
    reads = [
        f"{BELAY_BUCKET}/marin/tokenizers/hero-bpe-v16384/hf-hub-1.21.0/tokenizer.json",
        f"{BELAY_BUCKET}/marin/compilation-cache/jit_add-abc",
        f"{temp_bucket}/tmp/ttl=30d/xla-per-fusion-autotune/tree/entry",
    ]
    for path in reads:
        policy = coreweave_bucket_policy(path.split("/", 1)[0], temp_bucket)
        assert not denied(policy, "s3:GetObject", f"arn:aws:s3:::{path}")
        assert denied(policy, "s3:PutObject", f"arn:aws:s3:::{path}")


def test_hero_archive_carveout_protects_only_kept_paths() -> None:
    temp_bucket = coreweave_temp_bucket(load_cluster_config("coreweave"))
    policy = json.loads(coreweave_bucket_policy(PROTECTED_HERO_BUCKET, temp_bucket))
    (hero_deny,) = [s for s in policy["Statement"] if s["Sid"] == "DenyHeroCheckpointDeletion"]
    resources = hero_deny["Resource"]

    kept_examples = (
        "marin/grug/hero-lce-log65536sq-step390k/2026.08.19.2/checkpoints/step-393491/manifest.ocdbt",
        "marin/grug/hero-ctx65k-merge-hb-avg11/checkpoints/step-390251/manifest.ocdbt",
        "marin/grug/hero-ctx65k-step372k/2026.08.19.2/checkpoints/step-390251/manifest.ocdbt",
        "marin/grug/hero-sft-fullab-step393k-v2/2026.09.10/checkpoints/step-400407/manifest.ocdbt",
        "marin/grug/hero-sft-fullab-step393k-v2-hf/config.json",
    )
    for path in kept_examples:
        arn = f"arn:aws:s3:::{PROTECTED_HERO_BUCKET}/{path}"
        assert any(fnmatch(arn, pattern) for pattern in resources), f"expected {arn} to remain protected"

    deletable_examples = (
        "marin/grug/hero-lce-log65536sq-step390k/2026.08.19.2/checkpoints/step-391000/manifest.ocdbt",
        "marin/grug/hero-ctx65k-step372k/2026.08.19.2/checkpoints/step-385500/manifest.ocdbt",
        "marin/grug/hero-main-step121638/checkpoints/step-100000/manifest.ocdbt",
        "marin/grug/hero-sft-fullab-step393k/2026.09.01/checkpoints/step-395000/manifest.ocdbt",
    )
    for path in deletable_examples:
        arn = f"arn:aws:s3:::{PROTECTED_HERO_BUCKET}/{path}"
        assert not any(fnmatch(arn, pattern) for pattern in resources), f"expected {arn} to be deletable"
