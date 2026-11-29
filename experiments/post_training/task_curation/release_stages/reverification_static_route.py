# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Correct a static probe's execution route using its exact sealed qualification."""

import argparse
import json
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from iris.cluster.types import ResourceSpec
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration

from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.graph import materialize_job_credentials
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    DefinitionProbe,
    DeterministicSample,
    compare_definitions,
)
from experiments.post_training.task_curation.release_stages.reverification_jobs import (
    REPO_ROOT,
    WorkerSubmission,
    require_clean_landed_checkout,
    submit_worker,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
    code_archive,
    git_value,
)
from experiments.post_training.task_curation.release_stages.reverification_prepare import (
    RegionalPreparation,
    population_sample,
)
from experiments.post_training.task_curation.release_stages.reverification_static_evidence import (
    StaticRouteRequest as StaticRouteRequest,
)
from experiments.post_training.task_curation.release_stages.reverification_static_evidence import (
    qualification_route as qualification_route,
)
from experiments.post_training.task_curation.release_stages.reverification_static_producer import derive_static_route


@dataclass(frozen=True)
class CorrectionInputs:
    plan: ReverificationPlan
    source: SourceReverification
    mode: str
    prior_comparison: ArtifactRef


def correction_inputs(request: StaticRouteRequest) -> CorrectionInputs:
    plan = ReverificationPlan.model_validate(read_ref(request.plan))
    preparation = read_ref(request.preparation)
    if (
        preparation["plan"] != request.plan.model_dump(mode="json")
        or preparation["revision"] != plan.current_revision
        or preparation["tree_sha"] != plan.current_tree_sha
    ):
        raise ValueError("Static correction requires the exact frozen preparation")
    sources = [source for source in plan.sources if source.source_id == request.source_id]
    rows = [row for row in preparation["results"] if row["source_id"] == request.source_id]
    if len(sources) != 1 or len(rows) != 1 or "comparison" not in rows[0]:
        raise ValueError("Static correction has no unique prior comparison")
    mode = qualification_route(sources[0], read_ref(request.summary))
    comparison_ref = ArtifactRef.model_validate(rows[0]["comparison"])
    return CorrectionInputs(plan, sources[0], mode, comparison_ref)


def run_correction(request: StaticRouteRequest, request_ref: ArtifactRef, driver: dict, scratch: Path) -> dict:
    bound = correction_inputs(request)
    plan, source = bound.plan, bound.source
    mode, prior_ref = bound.mode, bound.prior_comparison
    regional_worker(plan.cluster, plan.artifact_root, plan.artifact_root)
    previous = read_ref(prior_ref)
    if (
        previous["comparison"]["source_id"] != source.source_id
        or previous["comparison"]["old_definition"] != source.old_definition.model_dump(mode="json")
        or previous["comparison"]["current_definition"] != source.current_definition.model_dump(mode="json")
    ):
        raise ValueError("Static correction comparison belongs to another source or executable definition")
    sample_ref = ArtifactRef.model_validate(previous["comparison"]["sample"])
    frozen_sample = DeterministicSample.model_validate(read_ref(sample_ref))
    sample, records = population_sample(source)
    if sample != frozen_sample or previous["current_input"] != source.current_input:
        raise ValueError("Static correction changed the frozen source panel or input")
    baseline = DefinitionProbe.model_validate(read_ref(ArtifactRef.model_validate(previous["baseline_probe"])))
    if baseline.definition != source.old_definition or baseline.execution != "sealed-evidence":
        raise ValueError("Static route correction requires the exact sealed qualification baseline")
    if source.oracle_filter not in baseline.baseline_evidence:
        raise ValueError("The old baseline does not bind the route proof qualification")
    attempt = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex
    output = str(StoragePath(plan.artifact_root) / "static-route-corrections" / attempt)
    receipt_uri = str(StoragePath(output) / "correction.json")
    preparation = RegionalPreparation(plan, scratch, output)
    try:
        inputs, decode = preparation.raw_records(source, records)
        probe = preparation.static_probe(
            source, sample_ref, records, inputs, decode, baseline=False, docker_build_execution=mode
        )
    except Exception as error:
        # Execution failure is a sealed blocking result, never a matching outcome.
        reference = seal(
            receipt_uri,
            {
                "kind": "atlas-static-route-correction-v1",
                "state": "UNAVAILABLE",
                "request": request_ref.model_dump(mode="json"),
                "driver": driver,
                "supersedes_comparison": prior_ref.model_dump(mode="json"),
                "route_proof": request.summary.model_dump(mode="json"),
                "docker_build_execution": mode,
                "detail": f"{type(error).__name__}: {error}",
            },
        )
        return {"receipt": reference.model_dump(mode="json"), "state": "UNAVAILABLE"}
    comparison = compare_definitions(sample, sample_ref, baseline, probe)
    probe_ref = seal(str(StoragePath(output) / "current-static.json"), probe.model_dump(mode="json"))
    report = {
        "kind": "atlas-static-route-correction-v1",
        "request": request_ref.model_dump(mode="json"),
        "driver": driver,
        "supersedes_comparison": prior_ref.model_dump(mode="json"),
        "route_proof": request.summary.model_dump(mode="json"),
        "docker_build_execution": mode,
        "comparison": comparison.model_dump(mode="json"),
        "current_input": source.current_input,
        "baseline_probe": previous["baseline_probe"],
        "current_probe": probe_ref.model_dump(mode="json"),
    }
    reference = seal(receipt_uri, report)
    return {"receipt": reference.model_dump(mode="json"), "state": comparison.state.value}


def submit_correction(bound: CorrectionInputs, request_ref: ArtifactRef, job_name: str | None) -> str:
    """Submit only the independently registered source-scoped CPU correction."""
    plan = bound.plan
    if not job_name or job_name in {plan.prepare_job, plan.controls_job}:
        raise ValueError("Static route correction requires its separately registered job name")
    revision = require_clean_landed_checkout()
    if not guard.sha_is_ancestor(plan.current_revision, revision, REPO_ROOT):
        raise ValueError("Correction driver does not descend from the frozen definition")
    driver = {
        "revision": revision,
        "tree_sha": git_value(REPO_ROOT, "rev-parse", "HEAD^{tree}"),
        "code": code_archive(REPO_ROOT, revision, plan.artifact_root, write=True).model_dump(mode="json"),
    }
    driver_ref = seal(str(StoragePath(plan.artifact_root) / "drivers" / f"{revision}.json"), driver)
    return submit_worker(
        plan,
        WorkerSubmission(
            name=job_name,
            resources=ResourceSpec(cpu=16, memory="64GiB", disk="500GiB"),
            timeout=Duration.from_hours(1),
            secrets=(),
            references={"static-route-request-ref.json": request_ref, "static-route-driver-ref.json": driver_ref},
            command=(
                "uv",
                "run",
                "--frozen",
                "python",
                "-m",
                __spec__.name,
                "run",
                "--request-ref",
                "static-route-request-ref.json",
                "--driver-ref",
                "static-route-driver-ref.json",
            ),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("derive-ingest", "check", "submit", "run"))
    parser.add_argument("--request-ref", type=Path, required=True)
    parser.add_argument("--plan-ref", type=Path)
    parser.add_argument("--preparation-ref", type=Path)
    parser.add_argument("--producer-stage-ref", type=Path)
    parser.add_argument("--source-id")
    parser.add_argument("--driver-ref", type=Path)
    parser.add_argument("--job-name")
    args = parser.parse_args()
    configure_coreweave_s3()
    materialize_job_credentials()
    if args.mode == "derive-ingest":
        require_clean_landed_checkout()
        if not all((args.plan_ref, args.preparation_ref, args.producer_stage_ref, args.source_id)):
            parser.error("derive-ingest requires plan, preparation, producer-stage references and source-id")
        plan_ref = ArtifactRef.model_validate_json(args.plan_ref.read_text())
        preparation_ref = ArtifactRef.model_validate_json(args.preparation_ref.read_text())
        stage_ref = ArtifactRef.model_validate_json(args.producer_stage_ref.read_text())
        plan = ReverificationPlan.model_validate(read_ref(plan_ref))
        sources = [source for source in plan.sources if source.source_id == args.source_id]
        if len(sources) != 1:
            raise ValueError("Producer derivation requires one exact frozen source")
        proof = derive_static_route(sources[0], stage_ref)
        qualification_route(sources[0], proof.model_dump(mode="json"))
        root = StoragePath(plan.artifact_root) / "derived-static-routes"
        proof_ref = seal(
            str(root / f"{proof.producer_module_sha256}-{stage_ref.sha256}.json"), proof.model_dump(mode="json")
        )
        request = StaticRouteRequest(
            plan=plan_ref, preparation=preparation_ref, source_id=args.source_id, summary=proof_ref
        )
        correction_inputs(request)
        request_ref = seal(str(root / f"request-{stage_ref.sha256}.json"), request.model_dump(mode="json"))
        args.request_ref.write_text(request_ref.model_dump_json() + "\n")
        print(request_ref.model_dump_json())
        return
    request_ref = ArtifactRef.model_validate_json(args.request_ref.read_text())
    request = StaticRouteRequest.model_validate(read_ref(request_ref))
    bound = correction_inputs(request)
    plan = bound.plan
    if args.mode == "check":
        print(
            json.dumps(
                {
                    "source_id": bound.source.source_id,
                    "docker_build_execution": bound.mode,
                    "current_revision": plan.current_revision,
                    "tree_sha": plan.current_tree_sha,
                    "prior_comparison": bound.prior_comparison.model_dump(mode="json"),
                    "sql_writes": 0,
                    "provider_creations": 0,
                }
            )
        )
        return
    if args.mode == "submit":
        print("SUBMITTED " + submit_correction(bound, request_ref, args.job_name))
        return
    guard.assert_submission_allowed(REPO_ROOT)
    if args.driver_ref is None:
        raise ValueError("Registered correction worker requires its driver attestation")
    driver = read_ref(ArtifactRef.model_validate_json(args.driver_ref.read_text()))
    if driver["revision"] != guard.attested_revision():
        raise ValueError("Static route worker differs from its landed driver attestation")
    with tempfile.TemporaryDirectory(prefix="atlas-static-route-") as temporary:
        result = run_correction(request, request_ref, driver, Path(temporary))
    print("STATIC_ROUTE_RECEIPT " + json.dumps(result), flush=True)
    if result["state"] == "UNAVAILABLE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
