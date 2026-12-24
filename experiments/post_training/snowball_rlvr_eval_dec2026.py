# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch the full marin-2026-12-10 December evaluation policy from inside an Iris root job."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from fray.types import JobTags
from iris.client.client import iris_ctx
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from rigging.config_discovery import find_project_root
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.log_setup import configure_logging

from experiments.evaluation.launch import launch_group
from experiments.evaluation.policy.commands import (
    _load_policy,
    _prepare_targets,
    _print_launch_plan,
    _require_targets,
)
from experiments.evaluation.policy.identity import CheckoutState
from experiments.evaluation.policy.plan import plan_launch
from experiments.evaluation.policy.release import read_release

logger = logging.getLogger(__name__)


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default="marin-2026-12-10")
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--priority", default="batch")
    parser.add_argument("--evaluations", default=None, help="Comma-separated evaluation names; default all.")
    parser.add_argument("--federated-cluster", default="cw-rno2a")
    parser.add_argument("--secret-ref", action="append", default=[])
    parser.add_argument("--tracking-category", default="evaluation")
    parser.add_argument("--tracking-gh-issue", default="marin-community/marin-logbooks#134")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.priority.lower() not in {"batch", "interactive", "scavenger"}:
        raise ValueError(f"Priority {args.priority!r} disallowed for #134; use batch or interactive")

    policy = _load_policy(args.policy)
    configure_coreweave_s3()
    targets = _prepare_targets(_require_targets(policy, (), False, Path(args.model_config)))
    root = find_project_root()
    checkout = CheckoutState(commit=args.commit, dirty_tree=None)
    base_release = read_release(policy.base, root) if policy.base is not None else None

    eval_filter = frozenset(e.strip() for e in args.evaluations.split(",") if e.strip()) if args.evaluations else None
    plans = [
        plan_launch(
            policy,
            target.model,
            baseline=target.baseline,
            checkout=checkout,
            evaluations=eval_filter,
            rerun=frozenset(),
            base_release=base_release,
            released_commit=None,
            limit=None,
            priority_band=priority_band_value(args.priority),
            federated_cluster=args.federated_cluster,
            secret_refs=tuple(args.secret_ref),
            tags=JobTags(category=args.tracking_category, gh_issue=args.tracking_gh_issue),
        )
        for target in targets
    ]
    for plan in plans:
        _print_launch_plan(policy, plan, checkout)

    batches = [batch for plan in plans for batch in plan.batches]
    if args.dry_run or not batches:
        logger.info("Dry run or no batches to submit (batches=%d)", len(batches))
        return 0

    client = iris_ctx().client
    # When submitting from inside a cw-rno2a task, the local controller IS the target cluster
    # (not a federation hub), so match submission_cluster to target_cluster to omit the peer constraint.
    groups = [
        launch_group(
            replace(batch, submission_cluster=batch.accelerator.target_cluster or batch.submission_cluster),
            client,
        )
        for batch in batches
    ]
    for group in groups:
        print(
            f"SUBMITTED_EVAL_GROUP group_id={group.group_id} job_id={group.job.job_id} "
            f"records={group.records_prefix} n_evals={len(group.evaluations)}",
            flush=True,
        )
    failures = []
    for group in groups:
        status = group.job.wait(timeout=72 * 3600, poll_interval=30.0, raise_on_failure=False)
        print(f"FINISHED_EVAL_GROUP group_id={group.group_id} job_id={group.job.job_id} state={status.state}", flush=True)
        if status.state != job_pb2.JOB_STATE_SUCCEEDED:
            failures.append((group.group_id, group.job.job_id, status.state))
    if failures:
        raise RuntimeError(f"Evaluation groups failed: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
