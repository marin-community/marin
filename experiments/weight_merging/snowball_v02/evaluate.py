# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve a variant and run the four December policy evaluations on Iris."""

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from fray.types import JobTags
from iris.client.client import iris_ctx
from iris.resources.state import JobState, is_job_finished
from iris.rpc import job_pb2
from levanter.model_cache import DEFAULT_COMPLETE_MARKER
from marin.evaluation.model_config import load_model_config
from marin.merging.checkpoint import INCOMPLETE_NAME
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.evaluation.launch import launch_group
from experiments.evaluation.policy.identity import CheckoutState
from experiments.evaluation.policy.plan import plan_launch, prepare_model
from experiments.evaluation.policy.versions.marin_2026_12_10.policy import POLICY
from experiments.weight_merging.snowball_v02.followup import FAMILIES, TRACKS
from experiments.weight_merging.snowball_v02.lean_merge import RECIPES as LEAN_RECIPES
from experiments.weight_merging.snowball_v02.merge import CLUSTER, RECIPES, ROOT, V02, wait_for_artifact

EVALUATION_TRIALS = {"genomeqa": 5200, "gpqa-diamond": 594, "swebench-multilingual": 100, "ds-1000": 200}
EVALUATIONS = tuple(EVALUATION_TRIALS)
SECRET_REFS = ("secret/tasks/users/me/evals",)
RECORDS = "s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/evals"
FOLLOWUP_VARIANTS = (
    *LEAN_RECIPES,
    *(f"{track}-{family}" for track in TRACKS for family in FAMILIES),
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LaunchManifest:
    job: str
    records_prefix: str
    runs: dict[str, str]


def checkpoint_for_variant(variant: str) -> str:
    if variant == "control":
        wait_for_artifact(prefix_join(V02.path, DEFAULT_COMPLETE_MARKER))
        return V02.path
    wait_for_artifact(prefix_join(ROOT, f"provenance/{variant}.json"))
    model_path = prefix_join(ROOT, variant)
    marker = StoragePath(prefix_join(model_path, INCOMPLETE_NAME))
    while marker.exists():
        time.sleep(2)
    return model_path


def run(variant: str, checkout: CheckoutState, resume_families: tuple[str, ...] = ()) -> None:
    config = load_model_config(Path(__file__).with_name("serve.yaml"))
    if config.revision != V02.revision:
        raise ValueError("Serving config and control staging revisions differ")
    model = prepare_model(
        replace(
            config,
            name=f"sv02m-{variant}",
            location=checkpoint_for_variant(variant),
            revision=None,
            tokenizer=config.location,
            tokenizer_revision=config.revision,
        )
    )
    families = set(resume_families or EVALUATIONS)
    plan = plan_launch(
        POLICY,
        model,
        baseline=False,
        checkout=checkout,
        evaluations=resume_families or EVALUATIONS,
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE if resume_families else job_pb2.PRIORITY_BAND_BATCH,
        federated_cluster=CLUSTER,
        records_prefix=RECORDS,
        secret_refs=SECRET_REFS,
        tags=JobTags(category="evaluation"),
    )
    assigned = {evaluation.identity.eval_ref.name for batch in plan.batches for evaluation in batch.evaluations}
    if assigned != families:
        raise ValueError(f"Expected to submit {sorted(families)}: {plan.decisions}")
    if any(batch.accelerator.target_cluster != CLUSTER for batch in plan.batches):
        raise ValueError("The policy selected a different region")

    client = iris_ctx().client
    groups = []
    path = StoragePath(prefix_join(RECORDS, f"launch/{variant}.json"))
    manifest = [LaunchManifest(**entry) for entry in json.loads(path.read_text())] if resume_families else []
    if resume_families:
        prior_runs = {name: (group.records_prefix, run_id) for group in manifest for name, run_id in group.runs.items()}
        for batch in plan.batches:
            for evaluation in batch.evaluations:
                identity = evaluation.identity
                expected = (batch.records_prefix, identity.run_id)
                if prior_runs.get(identity.eval_ref.name) != expected:
                    raise ValueError(f"Resume would change the recorded run identity for {identity.eval_ref.name}")
    for batch in plan.batches:
        group = launch_group(replace(batch, submission_cluster=CLUSTER), client)
        groups.append(group)
        entry = LaunchManifest(
            str(group.job.job_id),
            group.records_prefix,
            {evaluation.eval_name: evaluation.run_id for evaluation in group.evaluations},
        )
        if resume_families:
            manifest = [
                replace(old, runs=remaining)
                for old in manifest
                if (remaining := {name: run_id for name, run_id in old.runs.items() if name not in entry.runs})
            ]
        manifest.append(entry)
        path.write_text(json.dumps([asdict(item) for item in manifest], indent=2))
        logger.info("Submitted %s: %s", group.job.job_id, entry.runs)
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
    parser.add_argument("--dirty-tree")
    parser.add_argument("--resume-families", nargs="+", choices=EVALUATIONS, default=())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    run(args.variant, CheckoutState(commit=args.commit, dirty_tree=args.dirty_tree), tuple(args.resume_families))


if __name__ == "__main__":
    main()
