# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plan and submit registered Atlas definition re-verification CPU jobs."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import job_pb2
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from rigging.timing import Duration
from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_deployment import region_deployment
from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    AccountIsolationRuling,
    ControlAccount,
    DaytonaControlEndpoint,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    code_archive,
    git_value,
    prepare_plan,
)
from experiments.post_training.task_curation.release_stages.reverification_prepare import (
    UV_DRIVER_ENVIRONMENT_KEYS,
    run_prepare,
)
from experiments.post_training.task_curation.release_stages.reverification_replacement import (
    TaskReplacementRequest,
    validate_failed_build,
)
from experiments.post_training.task_curation.release_stages.reverification_scope import (
    control_source_selection,
    current_scope_exclusions,
)
from experiments.post_training.task_curation.sources import all_sources

REPO_ROOT = Path(__file__).resolve().parents[4]


def require_clean_landed_checkout() -> str:
    guard.assert_submission_allowed(REPO_ROOT)
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    if dirty:
        raise ValueError("Re-verification requires a clean committed checkout")
    return guard.repo_head(REPO_ROOT)


@dataclass(frozen=True)
class WorkerSubmission:
    name: str
    resources: ResourceSpec
    timeout: Duration
    command: tuple[str, ...]
    references: dict[str, ArtifactRef]
    secrets: tuple[str, ...]
    extras: tuple[str, ...] = ()
    max_retries_preemption: int = 0


class RegionalWorkerTarget(Protocol):
    @property
    def cluster(self) -> str: ...

    @property
    def artifact_root(self) -> str: ...


def submit_workers(plan: RegionalWorkerTarget, specifications: tuple[WorkerSubmission, ...]) -> list[str]:
    """Bundle one clean landed driver for a registered batch of regional workers."""
    # Break the CLI -> proof reader -> ownership -> submission cycle.
    from experiments.post_training.task_curation.release_stages.__main__ import (  # noqa: PLC0415
        _bundled_landing_log,
        _submit_environment,
        _submit_secrets,
    )

    if not specifications or len({s.name for s in specifications}) != len(specifications):
        raise ValueError("Worker batch requires distinct registered names")
    references = {}
    for specification in specifications:
        for name, reference in specification.references.items():
            if name in references and references[name] != reference:
                raise ValueError("Worker batch has conflicting bundled references")
            references[name] = reference
    revision = require_clean_landed_checkout()
    if not guard.sha_is_ancestor(revision, guard.atlas_landed_tip(REPO_ROOT), REPO_ROOT):
        raise ValueError("The control driver is not landed on the maintained integration branch")
    deployment = region_deployment(plan.cluster)
    StoragePath(plan.artifact_root).relative_to(StoragePath(deployment.region_prefix))
    bundle = Path(tempfile.mkdtemp(prefix="atlas-reverification-bundle-"))
    subprocess.run(["git", "worktree", "add", "--detach", str(bundle), revision], cwd=REPO_ROOT, check=True)
    try:
        (bundle / "atlas-landing-log.jsonl").write_bytes(_bundled_landing_log(guard.landing_log_path(), revision))
        for name, reference in references.items():
            (bundle / name).write_text(reference.model_dump_json() + "\n")
        environment = _submit_environment()
        environment.update(
            {
                "UV_FROZEN": "1",
                "ATLAS_PUSH_LOG": "atlas-landing-log.jsonl",
                "MARIN_PREFIX": deployment.region_prefix,
                "MARIN_CLUSTER": plan.cluster,
            }
        )
        environment[guard.ATTESTED_REVISION_ENV] = revision
        base_secrets = _submit_secrets()
        with connect_controller(cluster_name=plan.cluster) as endpoint:
            with IrisClient.remote(
                endpoint.url,
                credentials=endpoint.credentials,
                workspace=bundle,
                extra_bundle_includes=["atlas-landing-log.jsonl", *references],
            ) as client:
                jobs = []
                for specification in specifications:
                    job = client.submit(
                        entrypoint=Entrypoint.from_command(*specification.command),
                        name=specification.name,
                        resources=specification.resources,
                        environment=EnvironmentSpec(
                            env_vars=environment,
                            secrets={**base_secrets, **{name: require_secret(name) for name in specification.secrets}},
                            extras=specification.extras,
                        ),
                        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
                        scheduling_timeout=Duration.from_hours(1),
                        timeout=specification.timeout,
                        max_retries_failure=0,
                        max_retries_preemption=specification.max_retries_preemption,
                        max_task_failures=0,
                    )
                    jobs.append(str(job.job_id))
                    print("SUBMITTED_REGISTERED_WORKER " + str(job.job_id), flush=True)
        return jobs
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(bundle)], cwd=REPO_ROOT, check=False)
        shutil.rmtree(bundle, ignore_errors=True)


def submit_worker(plan: RegionalWorkerTarget, specification: WorkerSubmission) -> str:
    """Submit one registered worker through the shared bundle path."""
    return submit_workers(plan, (specification,))[0]


def submit_prepare(plan: ReverificationPlan, plan_ref: ArtifactRef) -> str:
    """Submit only the registered preparation worker at the exact executable tree."""
    if guard.repo_head(REPO_ROOT) != plan.current_revision:
        raise ValueError("Preparation submission requires the frozen landed executable revision")
    return submit_worker(
        plan,
        WorkerSubmission(
            name=plan.prepare_job,
            resources=ResourceSpec(cpu=16, memory="64GiB", disk="200GiB"),
            timeout=Duration.from_hours(12),
            secrets=(),
            references={"reverification-plan-ref.json": plan_ref},
            command=(
                "uv",
                "run",
                "--frozen",
                "python",
                "-m",
                __spec__.name,
                "prepare-static",
                "--plan-ref",
                "reverification-plan-ref.json",
            ),
        ),
    )


def validate_control_retry(
    plan: ReverificationPlan,
    preparation_ref: ArtifactRef,
    job_name: str,
    prior_controls: ArtifactRef | None,
    ownership_reconciliation: ArtifactRef | None = None,
    endpoint: DaytonaControlEndpoint | None = None,
    account_isolation: AccountIsolationRuling | None = None,
) -> None:
    """Keep retry roots distinct and bound to their own resolved prior attempt."""
    if job_name == plan.controls_job:
        if prior_controls is not None or ownership_reconciliation is not None or account_isolation is not None:
            raise ValueError("A retry must use a new registered job name")
        return
    if prior_controls is None:
        raise ValueError("A separately registered retry requires its previous sealed control receipt")
    previous = read_ref(prior_controls)
    if (
        previous["kind"] != "atlas-definition-physical-controls-v1"
        or previous["preparation"] != preparation_ref.model_dump(mode="json")
        or (previous["revision"], previous["tree_sha"]) != (plan.current_revision, plan.current_tree_sha)
    ):
        raise ValueError("Retry evidence differs from its prior attempt")
    if previous["admission_blocked"] is not None:
        if account_isolation is not None:
            prior_endpoint = DaytonaControlEndpoint.model_validate(previous["driver"]["daytona"])
            if (
                endpoint is None
                or prior_endpoint.account.value != account_isolation.previous_account
                or endpoint.account.value != account_isolation.next_account
                or previous["driver"]["execution_job"] != account_isolation.previous_job
                or job_name != account_isolation.next_job
                or ownership_reconciliation is not None
            ):
                raise ValueError("Account isolation ruling does not bind this exact cross-account continuation")
            # The prior request stays held in its own account. This grants no
            # cleanup credit and cannot resume admission to that organization.
            return
        if ownership_reconciliation is None:
            raise ValueError("Retry evidence differs or its prior admission remains blocked")
        # Provider SDK dependencies remain optional for metadata-only planning.
        from experiments.post_training.task_curation.release_stages.reverification_ownership import (  # noqa: PLC0415
            validate_ownership_reconciliation,
        )

        validate_ownership_reconciliation(prior_controls, ownership_reconciliation)
    elif ownership_reconciliation is not None or account_isolation is not None:
        raise ValueError("An unblocked prior attempt has no ownership settlement to consume")


def submit_controls(
    plan: ReverificationPlan,
    plan_ref: ArtifactRef,
    preparation_ref: ArtifactRef,
    job_name: str,
    prior_controls: ArtifactRef | None,
    endpoint: DaytonaControlEndpoint,
    ownership_reconciliation: ArtifactRef | None = None,
    account_isolation: AccountIsolationRuling | None = None,
    task_replacement: ArtifactRef | None = None,
    source_selection: tuple[str, ...] | None = None,
) -> str:
    """Submit the registered physical worker against an immutable prepared panel."""
    revision = require_clean_landed_checkout()
    if not guard.sha_is_ancestor(plan.current_revision, revision, REPO_ROOT):
        raise ValueError("The physical driver does not descend from its frozen executable plan")
    prepared = read_ref(preparation_ref)
    if prepared["plan"] != plan_ref.model_dump(mode="json"):
        raise ValueError("Physical submission requires the exact plan used by preparation")
    validate_control_retry(
        plan, preparation_ref, job_name, prior_controls, ownership_reconciliation, endpoint, account_isolation
    )
    if task_replacement is not None:
        request = TaskReplacementRequest.model_validate(read_ref(task_replacement))
        if (
            request.job_name != job_name
            or request.prior_controls != prior_controls
            or request.owned_absence != ownership_reconciliation
            or not any(
                row.get("inputs") == request.prepared.model_dump(mode="json") and row["source_id"] == request.source_id
                for row in prepared["results"]
            )
        ):
            raise ValueError("Task replacement does not bind this registered retry and its resolved prior preparation")
        validate_failed_build(request)
    current = {
        source.info.id: {
            **source.declaration.model_dump(mode="json"),
            "exclusion_claims": [claim.model_dump(mode="json") for claim in source.exclusion_claims],
        }
        for source in all_sources().values()
    }
    previous_scope = read_ref(prior_controls).get("out_of_scope", {}) if prior_controls else {}
    driver = {
        "revision": revision,
        "tree_sha": git_value(REPO_ROOT, "rev-parse", "HEAD^{tree}"),
        "code": code_archive(REPO_ROOT, revision, plan.artifact_root, write=True).model_dump(mode="json"),
        "scope_exclusions": current_scope_exclusions(plan, current, previous_scope, source_ids=source_selection),
        "daytona": endpoint.model_dump(mode="json"),
        "execution_job": job_name,
        "planned_job": plan.controls_job,
        "retry_of": prior_controls.model_dump(mode="json") if prior_controls else None,
        "source_selection": source_selection,
        "ownership_reconciliation": (
            ownership_reconciliation.model_dump(mode="json") if ownership_reconciliation else None
        ),
        "account_isolation": account_isolation.model_dump(mode="json") if account_isolation else None,
    }
    if task_replacement is not None:
        driver["task_replacement"] = task_replacement.model_dump(mode="json")
        if source_selection is not None and request.source_id not in source_selection:
            raise ValueError("Task replacement must remain inside the selected retry source")
    if source_selection is not None:
        control_source_selection(plan, preparation_ref, driver, reader=read_ref)
    driver_ref = seal(str(StoragePath(plan.artifact_root) / "drivers" / f"{canonical_sha256(driver)}.json"), driver)
    return submit_worker(
        plan,
        WorkerSubmission(
            name=job_name,
            resources=ResourceSpec(cpu=8, memory="32GiB", disk="200GiB"),
            timeout=Duration.from_hours(24),
            secrets=(endpoint.account.credential_name,),
            references={
                "reverification-plan-ref.json": plan_ref,
                "preparation-ref.json": preparation_ref,
                "control-driver-ref.json": driver_ref,
            },
            command=(
                "uv",
                "run",
                "--frozen",
                "--all-packages",
                "--extra",
                "daytona",
                "python",
                "-m",
                __spec__.name,
                "controls",
                "--plan-ref",
                "reverification-plan-ref.json",
                "--preparation-ref",
                "preparation-ref.json",
                "--driver-ref",
                "control-driver-ref.json",
            ),
        ),
    )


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
    plan.add_argument("--deferral-ref", type=Path)
    for name in ("submit-prepare", "prepare-static", "submit-controls", "controls"):
        command = modes.add_parser(name)
        command.add_argument("--plan-ref", type=Path, required=True)
        if name in {"submit-controls", "controls"}:
            command.add_argument("--preparation-ref", type=Path, required=True)
        if name == "submit-controls":
            command.add_argument("--job-name", required=True, help="The exact root registered before submission")
            command.add_argument("--prior-controls-ref", type=Path, help="Previous sealed receipt for a new retry root")
            command.add_argument(
                "--daytona-target", required=True, help="Explicit RL provider target, sealed in the driver"
            )
            command.add_argument("--daytona-api-url", default=DEFAULT_DAYTONA_API_URL)
            command.add_argument("--daytona-account", type=ControlAccount, choices=list(ControlAccount), required=True)
            command.add_argument("--daytona-cpu-budget", type=int)
            command.add_argument("--ownership-reconciliation-ref", type=Path)
            command.add_argument("--account-isolation-ruling", type=Path)
            command.add_argument("--task-replacement-ref", type=Path)
            command.add_argument("--source-id", action="append", help="Execute only these retry source panels")
        if name == "controls":
            command.add_argument("--driver-ref", type=Path, required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    # CLI execution needs graph credentials; pure receipt readers do not.
    from experiments.post_training.task_curation.release_stages.graph import (  # noqa: PLC0415
        materialize_job_credentials,
    )

    materialize_job_credentials()
    if args.mode == "plan":
        triggers = ArtifactRef.model_validate_json(args.triggers_ref.read_text())
        bindings = ArtifactRef.model_validate_json(args.bindings_ref.read_text())
        deferral = ArtifactRef.model_validate_json(args.deferral_ref.read_text()) if args.deferral_ref else None
        if args.write:
            require_clean_landed_checkout()
            triggers = seal(f"{args.artifact_root}/inputs/triggers.json", read_ref(triggers))
            bindings = seal(f"{args.artifact_root}/inputs/bindings.json", read_ref(bindings))
            if deferral is not None:
                deferral = seal(f"{args.artifact_root}/inputs/deferrals.json", read_ref(deferral))
        result = prepare_plan(
            REPO_ROOT,
            triggers=triggers,
            bindings=bindings,
            artifact_root=args.artifact_root,
            cluster=args.cluster,
            prepare_job=args.prepare_job,
            controls_job=args.controls_job,
            write=args.write,
            deferral_ref=deferral,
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
    if args.mode == "submit-controls":
        preparation = ArtifactRef.model_validate_json(args.preparation_ref.read_text())
        prior = ArtifactRef.model_validate_json(args.prior_controls_ref.read_text()) if args.prior_controls_ref else None
        endpoint = DaytonaControlEndpoint(
            api_url=args.daytona_api_url,
            target=args.daytona_target,
            account=args.daytona_account,
            cpu_budget=args.daytona_cpu_budget,
        )
        reconciliation = (
            ArtifactRef.model_validate_json(args.ownership_reconciliation_ref.read_text())
            if args.ownership_reconciliation_ref
            else None
        )
        isolation = (
            AccountIsolationRuling.model_validate_json(args.account_isolation_ruling.read_text())
            if args.account_isolation_ruling
            else None
        )
        print(
            "SUBMITTED "
            + submit_controls(
                frozen,
                reference,
                preparation,
                args.job_name,
                prior,
                endpoint,
                reconciliation,
                isolation,
                (
                    ArtifactRef.model_validate_json(args.task_replacement_ref.read_text())
                    if args.task_replacement_ref
                    else None
                ),
                tuple(args.source_id) if args.source_id else None,
            )
        )
        return
    guard.assert_submission_allowed(REPO_ROOT)
    for key in UV_DRIVER_ENVIRONMENT_KEYS:
        os.environ.pop(key, None)
    if args.mode == "controls":
        # Provider extras are optional for metadata planning and CPU preparation.
        from experiments.post_training.task_curation.release_stages.reverification_controls import (  # noqa: PLC0415
            run_controls,
        )

        driver = read_ref(ArtifactRef.model_validate_json(args.driver_ref.read_text()))
        if driver["revision"] != guard.attested_revision():
            raise ValueError("The physical controller differs from its landed driver attestation")
        endpoint = DaytonaControlEndpoint.model_validate(driver.get("daytona"))
        require_secret(endpoint.account.credential_name)
        preparation = ArtifactRef.model_validate_json(args.preparation_ref.read_text())
        prior = ArtifactRef.model_validate(driver["retry_of"]) if driver["retry_of"] else None
        reconciliation = (
            ArtifactRef.model_validate(driver["ownership_reconciliation"])
            if driver.get("ownership_reconciliation")
            else None
        )
        isolation = (
            AccountIsolationRuling.model_validate(driver["account_isolation"])
            if driver.get("account_isolation")
            else None
        )
        validate_control_retry(frozen, preparation, driver["execution_job"], prior, reconciliation, endpoint, isolation)
        with tempfile.TemporaryDirectory(prefix="atlas-physical-controls-") as temporary:
            result = run_controls(frozen, preparation, Path(temporary), driver)
        print("CONTROL_RECEIPT " + json.dumps(result["receipt"]), flush=True)
        if (
            result["states"].get("UNAVAILABLE")
            or result["admission_blocked"]
            or result["plan_unavailable"]
            or result["preparation_blockers"]
        ):
            raise SystemExit(1)
        return
    if guard.attested_revision() != frozen.current_revision:
        raise ValueError("The regional worker differs from its frozen executable revision")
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
