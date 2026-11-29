# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plan and submit registered Atlas definition re-verification CPU jobs."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import job_pb2
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration

from experiments.post_training.task_curation.atlas_deployment import region_deployment
from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.__main__ import (
    _bundled_landing_log,
    _submit_environment,
    _submit_secrets,
)
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.graph import materialize_job_credentials
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification_plan import ReverificationPlan, prepare_plan
from experiments.post_training.task_curation.release_stages.reverification_prepare import (
    UV_DRIVER_ENVIRONMENT_KEYS,
    run_prepare,
)

REPO_ROOT = Path(__file__).resolve().parents[4]


def require_clean_landed_checkout() -> str:
    guard.assert_submission_allowed(REPO_ROOT)
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    if dirty:
        raise ValueError("Re-verification requires a clean committed checkout")
    return guard.repo_head(REPO_ROOT)


def submit_prepare(plan: ReverificationPlan, plan_ref: ArtifactRef) -> str:
    """Submit only a clean landed worker at the plan's exact executable tree."""
    revision = require_clean_landed_checkout()
    if revision != plan.current_revision or not guard.sha_is_ancestor(
        revision, guard.atlas_landed_tip(REPO_ROOT), REPO_ROOT
    ):
        raise ValueError("Re-verification submission requires the frozen landed executable revision")
    StoragePath(plan.artifact_root).relative_to(StoragePath(region_deployment(plan.cluster).region_prefix))
    bundle = Path(tempfile.mkdtemp(prefix="atlas-reverification-bundle-"))
    subprocess.run(["git", "worktree", "add", "--detach", str(bundle), revision], cwd=REPO_ROOT, check=True)
    try:
        (bundle / "atlas-landing-log.jsonl").write_bytes(_bundled_landing_log(guard.landing_log_path(), revision))
        (bundle / "reverification-plan-ref.json").write_text(plan_ref.model_dump_json() + "\n")
        environment = _submit_environment()
        environment.update({"UV_FROZEN": "1", "ATLAS_PUSH_LOG": "atlas-landing-log.jsonl"})
        environment[guard.ATTESTED_REVISION_ENV] = revision
        command = [
            "uv",
            "run",
            "--frozen",
            "python",
            "-m",
            "experiments.post_training.task_curation.release_stages.reverification_jobs",
            "prepare-static",
            "--plan-ref",
            "reverification-plan-ref.json",
        ]
        with connect_controller(cluster_name=plan.cluster) as endpoint:
            with IrisClient.remote(
                endpoint.url,
                credentials=endpoint.credentials,
                workspace=bundle,
                extra_bundle_includes=["atlas-landing-log.jsonl", "reverification-plan-ref.json"],
            ) as client:
                job = client.submit(
                    entrypoint=Entrypoint.from_command(*command),
                    name=plan.prepare_job,
                    resources=ResourceSpec(cpu=16, memory="64GiB", disk="500GiB"),
                    environment=EnvironmentSpec(env_vars=environment, secrets=_submit_secrets()),
                    priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
                    scheduling_timeout=Duration.from_hours(1),
                    timeout=Duration.from_hours(12),
                    max_retries_failure=0,
                    max_retries_preemption=0,
                    max_task_failures=0,
                )
        return str(job.job_id)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(bundle)], cwd=REPO_ROOT, check=False)
        shutil.rmtree(bundle, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    plan = modes.add_parser("plan", help="Freeze source/definition metadata; no source data or provider calls")
    plan.add_argument("--triggers-ref", type=Path, required=True)
    plan.add_argument("--bindings-ref", type=Path, required=True)
    plan.add_argument("--artifact-root", required=True)
    plan.add_argument("--cluster", required=True)
    plan.add_argument("--prepare-job", required=True)
    plan.add_argument("--controls-job", required=True)
    plan.add_argument("--write", action="store_true")
    plan.add_argument("--output", type=Path, required=True)
    for name in ("submit-prepare", "prepare-static"):
        command = modes.add_parser(name)
        command.add_argument("--plan-ref", type=Path, required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    materialize_job_credentials()
    if args.mode == "plan":
        triggers = ArtifactRef.model_validate_json(args.triggers_ref.read_text())
        bindings = ArtifactRef.model_validate_json(args.bindings_ref.read_text())
        if args.write:
            require_clean_landed_checkout()
            triggers = seal(f"{args.artifact_root}/inputs/triggers.json", read_ref(triggers))
            bindings = seal(f"{args.artifact_root}/inputs/bindings.json", read_ref(bindings))
        result = prepare_plan(
            REPO_ROOT,
            triggers=triggers,
            bindings=bindings,
            artifact_root=args.artifact_root,
            cluster=args.cluster,
            prepare_job=args.prepare_job,
            controls_job=args.controls_job,
            write=args.write,
        )
        args.output.write_text(result.model_dump_json(indent=2) + "\n")
        if args.write:
            reference = seal(f"{args.artifact_root}/plan.json", result.model_dump(mode="json"))
            args.output.with_suffix(".ref.json").write_text(reference.model_dump_json() + "\n")
        print(
            json.dumps(
                {
                    "sources": len(result.sources),
                    "unavailable": result.unavailable,
                    "pending": len(result.pending),
                    "out_of_scope": list(result.out_of_scope),
                    "write": args.write,
                }
            )
        )
        return
    reference = ArtifactRef.model_validate_json(args.plan_ref.read_text())
    frozen = ReverificationPlan.model_validate(read_ref(reference))
    if args.mode == "submit-prepare":
        print("SUBMITTED " + submit_prepare(frozen, reference))
        return
    guard.assert_submission_allowed(REPO_ROOT)
    if guard.attested_revision() != frozen.current_revision:
        raise ValueError("The regional worker differs from its frozen executable revision")
    for key in UV_DRIVER_ENVIRONMENT_KEYS:
        os.environ.pop(key, None)
    output = os.environ.get("IRIS_OUTPUT_DIR")
    with tempfile.TemporaryDirectory(prefix="atlas-reverification-") as temporary:
        result = run_prepare(frozen, reference, Path(temporary))
    if output:
        target = Path(output)
        target.mkdir(parents=True, exist_ok=True)
        (target / "prepare-ref.json").write_text(json.dumps(result["receipt"]) + "\n")
    print(json.dumps({"receipt": result["receipt"], "states": result["states"], "unavailable": result["unavailable"]}))
    if result["unavailable"] or result["states"].get("UNAVAILABLE"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
