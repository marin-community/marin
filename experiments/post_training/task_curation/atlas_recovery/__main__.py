# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Explicit runtime verbs for the separately approved recovery experiment."""

import argparse

from iris.cluster.client import get_job_info

from experiments.post_training.task_curation.atlas_recovery.bindings import (
    read_manifest,
    scratch_engine,
    service,
    submitter,
)
from experiments.post_training.task_curation.atlas_recovery.credentials import COMMAND_ROLE
from experiments.post_training.task_curation.atlas_recovery.deadline import absolute_deadline
from experiments.post_training.task_curation.atlas_recovery.dispatch import DispatchMode, dispatch_caller
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, JobKind, jobs
from experiments.post_training.task_curation.atlas_recovery.postgres import run_postgres
from experiments.post_training.task_curation.atlas_recovery.root import run_control


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verb", choices=("postgres", "control", "dispatch"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--case", type=Case)
    parser.add_argument("--mode", type=DispatchMode)
    args = parser.parse_args()
    manifest = read_manifest(args.manifest, args.sha256)
    expected = next(
        job for job in jobs() if job.kind == (JobKind.POSTGRES if args.verb == "postgres" else JobKind.CONTROL)
    )
    info = get_job_info()
    if info is None or str(info.job_id) != expected.name or info.worker_region != manifest.region:
        raise ValueError("runtime verb does not match its registered root identity")
    if args.verb == "postgres":
        run_postgres(manifest)
    elif args.verb == "control":
        run_control(manifest, uri=args.manifest, digest=args.sha256)
    else:
        if args.case is None or args.mode is None:
            parser.error("dispatch requires --case and --mode")
        with absolute_deadline(manifest.deadline):
            engine = scratch_engine(manifest, role=COMMAND_ROLE)
            try:
                dispatch_caller(
                    service(engine, manifest),
                    submitter(engine, manifest),
                    manifest,
                    args.case,
                    args.mode,
                    manifest_uri=args.manifest,
                )
            finally:
                engine.dispose()


if __name__ == "__main__":
    main()
