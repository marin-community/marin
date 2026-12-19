# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch Packed's evaluation groups from an Iris task in the model's region."""

from dataclasses import replace

import click
import draccus
from fray.types import JobTags
from iris.client.client import iris_ctx
from iris.rpc import job_pb2
from marin.evaluation.model_config import ModelConfig
from marin.evaluation.runner import wait_and_report
from rigging.filesystem.storage_path import StoragePath
from rigging.provenance import Provenance

from experiments.evaluation.launch import launch_group
from experiments.evaluation.policy.identity import CheckoutState
from experiments.evaluation.policy.plan import plan_launch, prepare_model
from experiments.evaluation.policy.schema import validate_policy
from experiments.evaluation.policy.versions import POLICIES

EVAL_COMMIT = "8bae30cc6832e284847a1b0853c68493250f1cbb"
CLUSTER = "cw-rno2a"
EVAL_SECRET = "secret/tasks/users/me/evals"
ISSUE = "https://github.com/marin-community/marin-logbooks/issues/134"
MODEL_NAMES = {
    "longctx": "snowball-67b-a2b-packed-longctx-swap-262k",
    "eot": "snowball-67b-a2b-packed-1005-eot-262k",
}
GROUPS = {
    "marin-2026-12-10": (
        "gpqa-diamond,arc-agi-2,pdbthink,ifbench,livecodebench,mrcr,longbench-v2",
        "genomeqa,supergpqa-2500",
        "simpleqa-verified,facts-grounding-v2,imo-answerbench,imo-proofbench",
        "physics-verified,frontierscience-olympiad,frontierscience-research,multichallenge",
        "tb2,ds-1000,ot-tblite",
        "swebench-multilingual,swebench-pro-hard,swebench-science",
    ),
    "marin-2026-11-20-trial": (
        "boolq,cruxeval,gpqa-diamond,humanevalplus,ifbench,math500,mbppplus,mmlu-pro,mrcr,mrcr-32k,mrcr-65k,nupa,piqa,truthfulqa",
        "winogrande,aime24,olympiadbench,financebench,gsm8k-0shot,triviaqa",
        "tb2-recovery,ot-tblite-recovery,swebench-verified,ds-1000-local,bfclparity-pi",
    ),
}


@click.command()
@click.option("--packed-model-yaml", required=True, help="Original Packed serving model configuration.")
@click.option("--export", required=True, help="Canonical HF export directory for this variant.")
@click.option("--arm", type=click.Choice(list(MODEL_NAMES)), default="longctx")
@click.option("--run", is_flag=True, help="Submit the resolved evaluation batches on this Iris peer.")
def main(packed_model_yaml: str, export: str, arm: str, run: bool) -> None:
    """Reuse the pinned policy planner and submit via Iris's in-cluster client."""
    source = Provenance.capture()
    if not source.base_commit or not EVAL_COMMIT.startswith(source.base_commit):
        raise ValueError(f"Expected the Packed eval runtime at {EVAL_COMMIT}")
    if not (StoragePath(export) / "export_complete.json").exists():
        raise ValueError(f"Export is incomplete: {export}")
    control_model = draccus.loads(ModelConfig, packed_model_yaml)
    model = prepare_model(replace(control_model, name=MODEL_NAMES[arm], location=export))
    checkout = CheckoutState(commit=EVAL_COMMIT, dirty_tree=source.tree_hash if source.dirty else None)
    batches = []
    for version, groups in GROUPS.items():
        policy = POLICIES[version]
        validate_policy(policy)
        if policy.base is not None:
            raise ValueError(f"Expected {version} to have no carried release")
        for group in groups:
            plan = plan_launch(
                policy,
                model,
                baseline=False,
                checkout=checkout,
                evaluations=frozenset(group.split(",")),
                priority_band=job_pb2.PRIORITY_BAND_BATCH,
                federated_cluster=CLUSTER,
                secret_refs=(EVAL_SECRET,),
                tags=JobTags(category="evaluation", gh_issue=ISSUE),
            )
            batches.extend(plan.batches)
    click.echo(f"{sum(len(batch.evaluations) for batch in batches)} evaluations in {len(batches)} batches")
    if run:
        client = iris_ctx().client
        if client is None:
            raise RuntimeError("An in-region Iris client is required to launch evaluation")
        groups = [launch_group(replace(batch, submission_cluster=CLUSTER), client) for batch in batches]
        if not wait_and_report(groups):
            raise click.ClickException("One or more evaluation batches did not succeed")


if __name__ == "__main__":
    main()
