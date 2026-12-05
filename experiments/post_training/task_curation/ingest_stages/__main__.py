# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One-source Atlas ingest and repair with independent starting-state gates."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_db_store import configured_atlas_store
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.db_qualification import commit_qualification
from experiments.post_training.task_curation.ingest_stages.eligibility import require_current_starting_state
from experiments.post_training.task_curation.ingest_stages.graph import (
    IngestExecution,
    execution_pin,
    require_parent_identity,
)
from experiments.post_training.task_curation.ingest_stages.guard import (
    SourceWitness,
    assert_checkout_allowed,
    checkout_witness,
)
from experiments.post_training.task_curation.ingest_stages.host_inputs import metadata_inputs
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    IngestMode,
    IngestStage,
    load_ingest_config,
)
from experiments.post_training.task_curation.ingest_stages.planning import derive_execution
from experiments.post_training.task_curation.ingest_stages.preflight import worker_preflight
from experiments.post_training.task_curation.ingest_stages.publication_parent import PARENT_ROLE, publication_execution
from experiments.post_training.task_curation.ingest_stages.queue import QueueClaim, claim_queue
from experiments.post_training.task_curation.ingest_stages.receipts import stored_stage_receipt
from experiments.post_training.task_curation.ingest_stages.requester import authenticated_requester
from experiments.post_training.task_curation.ingest_stages.resume import execution_checkout, frozen_execution
from experiments.post_training.task_curation.ingest_stages.source_closure import close_source_main
from experiments.post_training.task_curation.ingest_stages.submission import (
    job_name,
    review_sample,
    sample_job_name,
    submit_worker,
    upload_metadata,
    verify_acceptance_evidence,
)
from experiments.post_training.task_curation.ingest_stages.worker import WorkerPhase, worker_argv
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

REPO_ROOT = Path(__file__).resolve().parents[4]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", type=IngestMode, choices=list(IngestMode))
    parser.add_argument("mode", choices=("preflight", "dry-run", "run", "measure"))
    parser.add_argument("--config", type=Path, required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument(
        "--execution-revision", help="Resume an existing sealed execution at this full landed revision"
    )
    continuation.add_argument(
        "--publish-from-execution", help="Publish from sealed SAMPLE evidence under a new code identity"
    )
    parser.add_argument(
        "--queue", type=Path, default=Path.home() / "Documents/experiments/active/new-rl-data-ingest/CANDIDATES.md"
    )
    parser.add_argument(
        "--watchdog-feed", type=Path, default=Path.home() / "Documents/experiments/active/job-watchdog/alerts.jsonl"
    )
    parser.add_argument("--landing-log", type=Path, default=Path.home() / ".local/share/atlas-push/landings.jsonl")
    return parser


def alert(feed: Path, kind: str, source_id: str, evidence: dict) -> None:
    feed.parent.mkdir(parents=True, exist_ok=True)
    with feed.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(
            json.dumps({"at": datetime.now(UTC).isoformat(), "kind": kind, "source_id": source_id, **evidence}) + "\n"
        )


def execute(args: argparse.Namespace) -> dict:
    policy = load_ingest_config(args.config)
    if policy.mode is not args.workflow:
        raise ValueError("The config mode does not match this command's workflow")
    if len(policy.intended_use) != 1:
        raise ValueError("The canonical Atlas declaration supports one intended use per source")
    configure_coreweave_s3()
    with TemporaryDirectory(prefix="atlas-ingest-host-") as temporary:
        output = Path(temporary)
        references = metadata_inputs(policy, REPO_ROOT, args.queue, output)
        execution = derive_execution(args.config, REPO_ROOT, worker_argv(policy.mode), references)
        # EVERY entry path refuses a non-Excluded source: the resume's sealed
        # starting snapshot predates the served state (the rspec resume ran
        # repair stages on an Available source whose admission landed after the
        # original submission), so the eligibility check runs against the
        # CURRENT served declarations before any resume freezes the execution
        # to its sealed artifacts.
        require_current_starting_state(policy)
        verify_acceptance_evidence(policy)
        if args.execution_revision:
            execution = frozen_execution(execution, args.execution_revision, REPO_ROOT)
        if args.publish_from_execution:
            execution = publication_execution(execution, args.publish_from_execution, REPO_ROOT, output)
        with execution_checkout(execution, REPO_ROOT) as worker_root:
            witness = checkout_witness(worker_root, policy)
            local_references = dict(references)
            if args.publish_from_execution:
                local_references[PARENT_ROLE] = execution.initial_artifacts[PARENT_ROLE]
            local = execution.model_copy(update={"initial_artifacts": local_references})
            preflight = worker_preflight(local, witness, worker_root)
            if args.publish_from_execution:
                jobs = [job_name(execution, WorkerPhase.PUBLICATION)]
            else:
                jobs = [
                    job_name(execution, WorkerPhase.PREPARE),
                    sample_job_name(execution),
                    job_name(execution, WorkerPhase.COMPLETE),
                ]
            if args.mode != "run" and args.mode != "measure":
                return {
                    "workflow": policy.mode.value,
                    "mode": args.mode,
                    "source_id": policy.source_id,
                    "source_revision": execution.source_revision,
                    "execution_sha256": canonical_sha256(execution.identity()),
                    "preflight": preflight,
                    "planned_jobs": jobs,
                    "worker_argv": list(execution.worker_argv),
                }
            if args.mode == "measure":
                # The held pending source's sanctioned measurement runs from a frozen
                # non-tip worktree and never reaches declare or landing.
                assert_checkout_allowed(
                    REPO_ROOT, policy, checkout_witness(REPO_ROOT, policy), args.landing_log, require_landed=False
                )
                assert_checkout_allowed(worker_root, policy, witness, args.landing_log, require_landed=False)
                return run_execution(args, execution, witness, partial(measure_only, args=args, worker_root=worker_root))
            assert_checkout_allowed(REPO_ROOT, policy, checkout_witness(REPO_ROOT, policy), args.landing_log)
            assert_checkout_allowed(worker_root, policy, witness, args.landing_log)
            if args.publish_from_execution:
                return run_execution(
                    args, execution, witness, partial(publish_and_land, args=args, worker_root=worker_root)
                )
            return run_execution(
                args, execution, witness, partial(complete_and_land, args=args, worker_root=worker_root)
            )


def run_execution(
    args: argparse.Namespace,
    execution: IngestExecution,
    witness: SourceWitness,
    completion: Callable[[IngestExecution, SourceWitness], dict],
) -> dict:
    """Use sealed original workers and the current host's validated result adapters."""
    policy = execution.policy
    lock_root = Path.home() / ".local/share/atlas-ingest/locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    with (lock_root / policy.digest()).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = StoragePath(execution.artifact_root) / "execution.json"
        if frozen.exists():
            previous = IngestExecution.model_validate_json(frozen.read_bytes())
            if (
                previous.policy != policy
                or previous.source_revision != execution.source_revision
                or previous.worker_argv != execution.worker_argv
                or {name: ref.sha256 for name, ref in previous.initial_artifacts.items()}
                != {name: ref.sha256 for name, ref in execution.initial_artifacts.items()}
            ):
                raise ValueError("Saved execution belongs to another source policy or code revision")
            execution = previous
        elif args.execution_revision:
            raise ValueError("The requested frozen execution disappeared before resume")
        else:
            execution = upload_metadata(execution)
            seal_manifest(execution.model_dump(mode="json"), str(frozen))
        captured = QueueClaim.model_validate(read_ref(execution.initial_artifacts["queue-claim"]))
        if policy.mode is IngestMode.INGEST and claim_queue(args.queue, policy, captured.selection) != captured:
            raise ValueError("Live queue claim differs from the frozen preflight selection")
        if not os.environ.get("GITHUB_TOKEN"):
            os.environ["GITHUB_TOKEN"] = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
        alert(args.watchdog_feed, "atlas-ingest-start", policy.source_id, {"revision": execution.source_revision})
        return completion(execution, witness)


def land_and_claim(args: argparse.Namespace, execution: IngestExecution, completed: ArtifactRef) -> dict:
    """Commit current DB lifecycle and claim the queue row's terminal verdict."""
    document = read_ref(completed)
    with configured_atlas_store() as store:
        # Regional workers already verified population bytes. The host binds only
        # receipt metadata; parent_receipt would stream those populations here.
        receipt, reference = stored_stage_receipt(
            store, execution_pin(execution), IngestStage.DECLARE, execution.policy.source_id
        )
        if reference != ArtifactRef.model_validate(document["stage_receipt"]):
            raise ValueError("Completed worker report differs from the DB-owned declare receipt")
        require_parent_identity(execution, IngestStage.DECLARE, receipt)
        outputs = {name: ref.model_dump(mode="json") for name, ref in receipt.outputs.items()}
        if document["outputs"] != outputs:
            raise ValueError("Completed worker outputs differ from the DB-owned declare receipt")
        declaration_ref = ArtifactRef.model_validate(outputs["declaration"])
        declaration = read_ref(declaration_ref)
        revision = commit_qualification(store, execution, completed, declaration)
    claim = QueueClaim.model_validate(read_ref(execution.initial_artifacts["queue-claim"]))
    with requests.Session() as session:
        terminal = authenticated_requester(session).terminal(claim, declaration["status"], declaration_ref)
    result = {
        "source_id": execution.policy.source_id,
        "status": declaration["status"],
        "qualification_sha256": revision,
        "receipt": completed.model_dump(mode="json"),
        "terminal": terminal.model_dump(mode="json"),
    }
    alert(args.watchdog_feed, "atlas-ingest-complete", execution.policy.source_id, result)
    return result


def complete_and_land(
    execution: IngestExecution,
    witness: SourceWitness,
    *,
    args: argparse.Namespace,
    worker_root: Path,
) -> dict:
    """The run mode's completion: the prepare and sample stages, the complete worker, the
    qualification landing and the terminal requester claim."""
    prepared = submit_worker(execution, witness, WorkerPhase.PREPARE, worker_root, args.landing_log)
    review_sample(prepared, execution, REPO_ROOT)
    completed = submit_worker(execution, witness, WorkerPhase.COMPLETE, worker_root, args.landing_log)
    return land_and_claim(args, execution, completed)


def publish_and_land(
    execution: IngestExecution,
    witness: SourceWitness,
    *,
    args: argparse.Namespace,
    worker_root: Path,
) -> dict:
    """The publish continuation's completion: the publication worker, the qualification
    landing and the terminal requester claim."""
    completed = submit_worker(execution, witness, WorkerPhase.PUBLICATION, worker_root, args.landing_log)
    return land_and_claim(args, execution, completed)


def measure_only(
    execution: IngestExecution,
    witness: SourceWitness,
    *,
    args: argparse.Namespace,
    worker_root: Path,
) -> dict:
    """The held pending source's sanctioned measurement: prepare and sample only, never declare or landing.

    The measurement runs from a frozen non-tip worktree, so the landed-tip gate does not
    apply; the declare worker and the qualification landing are refused — the rebuilt
    release, the version-2 census and the declaration land together in one atlas-push
    afterwards, which is what binds the new census.
    """
    prepared = submit_worker(
        execution, witness, WorkerPhase.PREPARE, worker_root, args.landing_log, require_landed=False
    )
    review_sample(prepared, execution, REPO_ROOT)
    result = {
        "source_id": execution.policy.source_id,
        "measurement": "prepare and sample sealed; the measurement mode refuses declare and landing",
        "prepared": prepared.model_dump(mode="json"),
    }
    alert(args.watchdog_feed, "atlas-ingest-measured", execution.policy.source_id, result)
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(json.dumps(execute(args), indent=2, sort_keys=True))
    return 0


def ingest_main() -> int:
    return main([IngestMode.INGEST.value, *sys.argv[1:]])


def repair_main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "close-source":
        # The typed closure verb shares the entry point; the s3-compat must be
        # configured before the command fetches its sealed receipts.
        return close_source_main(argv[1:])
    return main([IngestMode.REPAIR.value, *argv])


def continue_main() -> int:
    return main([IngestMode.CONTINUE.value, *sys.argv[1:]])


def improve_main() -> int:
    return main([IngestMode.IMPROVE.value, *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
