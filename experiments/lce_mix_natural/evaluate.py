# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired long-context evaluation of Snowball before and after the r4 extension."""

import argparse
from dataclasses import replace

from evalrecords.records import EvaluationSelection
from fray.types import JobTags
from iris.client.client import get_iris_ctx
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import ModelConfig, ResourceHint, load_model_config
from marin.evaluation.runner import wait_and_report
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.evaluation.evals import evaluation_for
from experiments.evaluation.launch import (
    LaunchSpec,
    launch_group,
    prepare_evaluation_batch,
)
from experiments.evaluation.models import MODEL_CATALOG_DIR
from experiments.marin_tokenizer import marin_tokenizer
from experiments.post_training.snowball_sft import HF_MODEL, HF_REVISION

REGIONAL_PREFIXES = {
    "cw-rno2a": "s3://marin-rno2a/marin",
    "cw-us-east-02a": "s3://marin-us-east-02a/marin",
}
DEFAULT_CLUSTER = "cw-rno2a"
DEFAULT_PRIORITY = "interactive"
PRIORITIES = ("batch", "interactive")
TOKENIZER_REVISION = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"
ISSUE = "https://github.com/marin-community/marin-logbooks/issues/162"
# The r4 extension run whose checkpoints the paired evaluation compares: step 157,000 of the
# existing 262K cooldown against up to 1,000 further updates; the sealed run reached update 916.
# The evaluation names the run's artifacts directly so it does not depend on the training preset
# that produced them.
LCE_RUN_NAME = "checkpoints/snowball/snowball-lce-mix-262k-16node"
LCE_RUN_VERSION = "2026.12.23.1"
LCE_START_STEP = 157_000
LCE_STEPS = 1_000
LCE_SEQ_LEN = 262_144


def evaluation_model(
    checkpoint: str,
    *,
    regional_prefix: str = REGIONAL_PREFIXES[DEFAULT_CLUSTER],
    trained_steps: int | None = None,
    model_location: str | None = None,
) -> ModelConfig:
    """Use identical serving, tokenizer and chat formatting for the paired checkpoints."""
    if checkpoint == "start":
        step = LCE_START_STEP
        location = model_location or prefix_join(regional_prefix, f"models/{HF_MODEL.replace('/', '--')}--{HF_REVISION}")
        identity = model_location or HF_REVISION
    else:
        # The trainer exports its last update as step-{steps - 1}, so the default serves step 999;
        # a sealed run passes the update it reached (916) and is served as that export.
        export_step = trained_steps if trained_steps is not None else LCE_STEPS - 1
        step = LCE_START_STEP + export_step
        export = f"hf/step-{export_step}"
        location = model_location or str(StoragePath.parse(regional_prefix) / LCE_RUN_NAME / LCE_RUN_VERSION / export)
        identity = model_location or f"{LCE_RUN_NAME}@{LCE_RUN_VERSION}:{export}"

    model = load_model_config(MODEL_CATALOG_DIR / "open-athena/Marin-Snowball-67B-A2B-v0.1.yaml")
    return replace(
        model,
        name=f"snowball-lce-step{step}",
        location=location,
        identity=identity,
        revision=None,
        tokenizer=marin_tokenizer,
        tokenizer_revision=TOKENIZER_REVISION,
        resource_hint=ResourceHint(gpu={"H100": 8}, memory="512g", disk="500g"),
        serve=replace(model.serve, data_parallel_size=8, max_model_len=LCE_SEQ_LEN, chat_template=MARIN_CHAT_TEMPLATE),
        evaluation_num_concurrent=16,
    )


def evaluation_spec(
    checkpoint: str,
    secret_refs: tuple[str, ...],
    *,
    plan: bool,
    cluster: str = DEFAULT_CLUSTER,
    priority: str = DEFAULT_PRIORITY,
    trained_steps: int | None = None,
    model_location: str | None = None,
    only: tuple[str, ...] = (),
) -> LaunchSpec:
    """Select the same catalog protocols and seed for both checkpoints."""
    regional_prefix = REGIONAL_PREFIXES[cluster]
    model = evaluation_model(
        checkpoint,
        regional_prefix=regional_prefix,
        trained_steps=trained_steps,
        model_location=model_location,
    )
    all_selected = (
        *(
            EvaluationSelection(label=f"mrcr-{window}", benchmark="mrcr", protocol=window)
            for window in ("32k", "65k", "128k", "256k")
        ),
        EvaluationSelection(label="ruler-202k", benchmark="ruler", protocol="202k"),
        evaluation_for("ruler-256k"),
        EvaluationSelection(label="longbench-v2", benchmark="longbench-v2", protocol="no-thinking"),
        evaluation_for("aa-lcr"),
        evaluation_for("gpqa-diamond"),
        evaluation_for("imo-answerbench"),
    )
    if only:
        wanted = set(only)
        selected = tuple(e for e in all_selected if e.label in wanted)
        missing = sorted(wanted - {e.label for e in selected})
        if missing:
            raise ValueError(f"Unknown evaluation labels: {missing}")
    else:
        selected = all_selected
    return LaunchSpec(
        model=model,
        evals=selected,
        platform=Platform.GPU,
        accelerator="H100x8",
        limit=None,
        records_prefix=prefix_join(regional_prefix, "evals"),
        submission_cluster=cluster,
        federated_cluster=cluster,
        priority_band=priority_band_value(priority),
        max_concurrent=2,
        version="snowball-lce-r4-2026.12.23",
        run_id=None if plan else f"lcemix-r4-{model.name}",
        description=f"#162 paired long-context extension evaluation: {model.name}",
        tags=JobTags(category="evaluation", gh_issue=ISSUE),
        secret_refs=secret_refs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=("start", "final"))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--cluster", default=DEFAULT_CLUSTER, choices=tuple(REGIONAL_PREFIXES))
    parser.add_argument("--priority", default=DEFAULT_PRIORITY, choices=PRIORITIES)
    parser.add_argument("--trained-steps", type=int, default=None)
    parser.add_argument("--model-location", default=None)
    parser.add_argument("--only", default="", help="comma-separated subset of eval labels to run")
    parser.add_argument("--secret-ref", action="append", default=[])
    args = parser.parse_args()
    only = tuple(label.strip() for label in args.only.split(",") if label.strip())
    spec = evaluation_spec(
        args.checkpoint,
        tuple(args.secret_ref),
        plan=args.plan,
        cluster=args.cluster,
        priority=args.priority,
        trained_steps=args.trained_steps,
        model_location=args.model_location,
        only=only,
    )
    batch = prepare_evaluation_batch(spec)
    if args.plan:
        print(f"{spec.model.name}: {spec.model.location} ({spec.accelerator}, {spec.federated_cluster})")
        for evaluation in batch.evaluations:
            print(evaluation.identity.eval_ref.name)
        return

    ctx = get_iris_ctx()
    if ctx is None or ctx.client is None:
        raise RuntimeError("Run the paired evaluation through an in-region Iris CPU job.")
    group = launch_group(batch, ctx.client)
    print(f"{group.job.job_id}: {group.records_prefix}")
    if not wait_and_report([group]):
        raise RuntimeError(f"Evaluation group {group.group_id} did not finish successfully.")


if __name__ == "__main__":
    main()
