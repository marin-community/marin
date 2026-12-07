# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run fault-injected callers inside one bounded real Iris workload allocation."""

import argparse
import os
import subprocess
import sys
from datetime import UTC, datetime

from finestore.atlas.execution_store import ExecutionConflict
from iris.cluster.client import get_job_info
from rigging.timing import Duration, ExponentialBackoff
from sqlalchemy import text

from experiments.post_training.task_curation.atlas_recovery.bindings import read_manifest, scratch_engine, service
from experiments.post_training.task_curation.atlas_recovery.credentials import COMMAND_ROLE
from experiments.post_training.task_curation.atlas_recovery.deadline import absolute_deadline
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, GateManifest, jobs
from experiments.post_training.task_curation.atlas_recovery.stage import completion_request, register_stage
from experiments.post_training.task_curation.atlas_recovery.subjects import identity

COMMITTED_EXIT = 73
CONFLICT_EXIT = 75
WORKER_MODULE = "experiments.post_training.task_curation.atlas_recovery.worker"


def _child_args(mode: str, manifest_uri: str, digest: str, case: Case) -> list[str]:
    return [
        sys.executable,
        "-m",
        WORKER_MODULE,
        mode,
        "--manifest",
        manifest_uri,
        "--sha256",
        digest,
        "--case",
        case.value,
    ]


def _remaining(manifest: GateManifest) -> float:
    return max(0.001, (manifest.deadline - datetime.now(UTC)).total_seconds())


def run_caller(manifest: GateManifest, case: Case, *, mode: str, manifest_uri: str) -> None:
    engine = scratch_engine(manifest, role=COMMAND_ROLE)
    try:
        execution = service(engine, manifest)
        registered = register_stage(execution, manifest, case, manifest_uri=manifest_uri)
        if mode == "register-and-die":
            os._exit(COMMITTED_EXIT)
        finish = completion_request(execution, manifest, case, registered)
        if mode == "finish-competing":
            finish = finish.model_copy(
                update={
                    "context": finish.context.model_copy(
                        update={"request_id": identity(manifest, f"competing/{case.value}")}
                    ),
                    "completion_intent_id": identity(manifest, f"competing-completion/{case.value}"),
                }
            )
        try:
            execution.finish_stage(finish)
        except ExecutionConflict:
            if mode not in ("finish", "finish-competing"):
                raise
            raise SystemExit(CONFLICT_EXIT) from None
    finally:
        engine.dispose()


def supervise(manifest: GateManifest, case: Case, *, manifest_uri: str, digest: str) -> None:
    if case == Case.ACCEPTED_UNRECORDED:
        engine = scratch_engine(manifest, role=COMMAND_ROLE)
        try:

            def released() -> bool:
                with engine.connect() as connection:
                    return (
                        connection.execute(
                            text("SELECT 1 FROM atlas_recovery.workload_release WHERE job_name=:name"),
                            {"name": next(job.name for job in jobs() if job.case == case)},
                        ).first()
                        is not None
                    )

            ExponentialBackoff().wait_until_or_raise(
                released,
                timeout=Duration.from_seconds(min(120, _remaining(manifest))),
                error_message="accepted-job recovery was not released by its fresh caller",
            )
        finally:
            engine.dispose()
    if case == Case.APPLICATION_FAILURE:
        raise RuntimeError("intentional synthetic application failure; never an inferred budget exhaustion")
    if case == Case.BUDGET_REFUSAL:
        raise RuntimeError("the budget-refusal case must never create a workload")
    if case == Case.REGISTRATION_REPLAY:
        first = subprocess.run(_child_args("register-and-die", manifest_uri, digest, case), timeout=_remaining(manifest))
        if first.returncode != COMMITTED_EXIT:
            raise RuntimeError("registration fault point did not commit and terminate its caller")
        subprocess.run(_child_args("stage", manifest_uri, digest, case), check=True, timeout=_remaining(manifest))
        return
    if case != Case.DUPLICATE_COMPLETION:
        run_caller(manifest, case, mode="stage", manifest_uri=manifest_uri)
        return
    # Registration is completed before the two fresh processes race finish_stage.
    first = subprocess.run(_child_args("register-and-die", manifest_uri, digest, case), timeout=_remaining(manifest))
    if first.returncode != COMMITTED_EXIT:
        raise RuntimeError("duplicate-completion setup did not commit registration")
    processes = []
    try:
        for mode in ("finish", "finish-competing"):
            processes.append(subprocess.Popen(_child_args(mode, manifest_uri, digest, case)))
        outcomes = sorted(process.wait(timeout=_remaining(manifest)) for process in processes)
        if outcomes != [0, CONFLICT_EXIT]:
            raise RuntimeError("concurrent completion callers did not produce one winning result")
        engine = scratch_engine(manifest, role=COMMAND_ROLE)
        try:
            with engine.connect() as connection:
                winner = connection.execute(
                    text("SELECT command_request_id FROM atlas_ledger.stage_completion WHERE run_id=:run"),
                    {"run": str(identity(manifest, f"run/{case.value}"))},
                ).scalar_one()
        finally:
            engine.dispose()
        modes = {
            identity(manifest, f"finish/{case.value}"): "finish",
            identity(manifest, f"competing/{case.value}"): "finish-competing",
        }
        if winner not in modes:
            raise RuntimeError("completion winner is not one of the two registered callers")
        mode = modes[winner]
        run_caller(manifest, case, mode=mode, manifest_uri=manifest_uri)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("worker", "stage", "register-and-die", "finish", "finish-competing"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--case", type=Case, required=True)
    args = parser.parse_args()
    manifest = read_manifest(args.manifest, args.sha256)
    expected = next(job for job in jobs() if job.case == args.case)
    info = get_job_info()
    if info is None or str(info.job_id) != expected.name or info.worker_region != manifest.region:
        raise ValueError("worker identity differs from its exact registered recovery case")
    with absolute_deadline(manifest.deadline):
        if args.mode == "worker":
            supervise(manifest, args.case, manifest_uri=args.manifest, digest=args.sha256)
        else:
            run_caller(manifest, args.case, mode=args.mode, manifest_uri=args.manifest)


if __name__ == "__main__":
    main()
