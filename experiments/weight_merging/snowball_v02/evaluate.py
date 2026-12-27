# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve a variant and run the four December policy evaluations on Iris."""

import argparse
import json
import logging
import time
from dataclasses import replace
from pathlib import Path

from fray.types import JobTags
from iris.client.client import iris_ctx
from iris.resources.state import JobState, is_job_finished
from iris.rpc import job_pb2
from marin.evaluation.model_config import load_model_config
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.evaluation.launch import launch_group
from experiments.evaluation.policy.identity import CheckoutState
from experiments.evaluation.policy.plan import plan_launch, prepare_model
from experiments.evaluation.policy.versions.marin_2026_12_10.policy import POLICY
from experiments.weight_merging.snowball_v02.followup import FAMILIES
from experiments.weight_merging.snowball_v02.lean_merge import RECIPES as LEAN_RECIPES
from experiments.weight_merging.snowball_v02.merge import CLUSTER, RECIPES, ROOT, V02, wait_for_artifact

EVALUATIONS = ("genomeqa", "gpqa-diamond", "swebench-multilingual", "ds-1000")
SECRET_REFS = ("secret/tasks/users/me/evals",)
RECORDS = "s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/evals"
FOLLOWUP_VARIANTS = (
    *LEAN_RECIPES,
    *(f"{track}-{family}" for track in ("m1", "lean") for family in FAMILIES),
)
logger = logging.getLogger(__name__)


def run(variant: str, checkout: CheckoutState) -> None:
    if variant == "control":
        wait_for_artifact(f"{V02.path}/.cache_metadata.json")
        model_path = V02.path
    else:
        wait_for_artifact(f"{ROOT}/provenance/{variant}.json")
        model_path = f"{ROOT}/{variant}"
        marker_fs, marker_path = filesystem_for(f"{model_path}/.merge-incomplete")
        while marker_fs.exists(marker_path):
            time.sleep(2)
    config = load_model_config(Path(__file__).with_name("serve.yaml"))
    model = prepare_model(
        replace(
            config,
            name=f"sv02m-{variant}",
            location=model_path,
            revision=None,
            tokenizer=config.location,
            tokenizer_revision=config.revision,
        )
    )
    plan = plan_launch(
        POLICY,
        model,
        baseline=False,
        checkout=checkout,
        evaluations=EVALUATIONS,
        priority_band=job_pb2.PRIORITY_BAND_BATCH,
        federated_cluster=CLUSTER,
        records_prefix=RECORDS,
        secret_refs=SECRET_REFS,
        tags=JobTags(category="evaluation"),
    )
    assigned = {evaluation.identity.eval_ref.name for batch in plan.batches for evaluation in batch.evaluations}
    if assigned != set(EVALUATIONS):
        raise ValueError(f"Expected all four fresh evaluations: {plan.decisions}")
    if any(batch.accelerator.target_cluster != CLUSTER for batch in plan.batches):
        raise ValueError("The policy selected a different region")

    client = iris_ctx().client
    groups = []
    manifest = []
    fs, path = filesystem_for(f"{RECORDS}/launch/{variant}.json")
    for batch in plan.batches:
        group = launch_group(replace(batch, submission_cluster=CLUSTER), client)
        groups.append(group)
        manifest.append(
            {
                "job": str(group.job.job_id),
                "records_prefix": group.records_prefix,
                "runs": {evaluation.eval_name: evaluation.run_id for evaluation in group.evaluations},
            }
        )
        fs.pipe_file(path, json.dumps(manifest, indent=2).encode())
        logger.info("Submitted %s: %s", group.job.job_id, manifest[-1]["runs"])
    pending = {str(group.job.job_id): group.job for group in groups}
    failed = []
    while pending:
        for name, job in tuple(pending.items()):
            state = job.state_only()
            if is_job_finished(state):
                del pending[name]
                logger.info("Finished %s in state %s", name, state.value)
                if state != JobState.SUCCEEDED:
                    failed.append(name)
        if pending:
            time.sleep(30)
    if failed:
        raise RuntimeError(f"Evaluation groups failed: {failed}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("control", *RECIPES, *FOLLOWUP_VARIANTS))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--dirty-tree", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    run(args.variant, CheckoutState(commit=args.commit, dirty_tree=args.dirty_tree))


if __name__ == "__main__":
    main()
