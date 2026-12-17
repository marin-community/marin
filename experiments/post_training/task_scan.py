# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize staged rollouts for a locked task selection."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import click
from finestore.rl.rollouts import GradeStatus
from finestore.rl.run_records import read_attempts, run_records_root
from finestore.rl.strata import MembershipState, SelectionManifest, read_selection_manifest
from finestore.rl.task_scan import read_scan_rollouts, scan_progress

from experiments.post_training.rl_compose import selection_artifact
from experiments.post_training.task_sets import task_set_ref


def summarize(store: str, manifest: SelectionManifest, stages: tuple[int, ...]) -> tuple[dict, list[dict]]:
    history = read_scan_rollouts(run_records_root(store))
    summaries, per_task = defaultdict(Counter), []
    for task in manifest.tasks.values():
        if task.state != MembershipState.ACTIVE:
            continue
        rows = history.get((task.task_id, task.task_digest), ())
        verdict, _ = scan_progress(rows, stages)
        counts = summaries[task.strata.family]
        counts.update(tasks=1, unscanned=int(not rows), rollouts=len(rows))
        counts[verdict.value] += 1
        counts.update(
            reward=sum(row.outcome.reward or 0 for row in rows),
            limited=sum(row.hit_limit for row in rows),
            did_not_submit=sum(row.outcome.status == GradeStatus.SUBMISSION_FAILURE for row in rows),
            loop_hit=sum(row.loop_hit for row in rows),
            invalid=sum(not row.valid for row in rows),
        )
        per_task.append(
            dict(
                task_id=task.task_id,
                task_digest=task.task_digest,
                family=task.strata.family,
                verdict=verdict,
                rollouts=len(rows),
            )
        )
    for counts in summaries.values():
        for key in ("reward", "limited", "did_not_submit", "loop_hit", "invalid"):
            counts[key] = counts[key] / counts["rollouts"] if counts["rollouts"] else None
    return dict(summaries), per_task


@click.command()
@click.argument("store")
@click.option("--tasks", required=True)
@click.option("--output", type=click.Path(path_type=Path, dir_okay=False))
def main(store: str, tasks: str, output: Path | None) -> None:
    manifest = read_selection_manifest(selection_artifact(tasks if "@" in tasks else task_set_ref(tasks)).path())
    if manifest is None:
        raise click.ClickException("The locked selection has no manifest")
    configs = [row.config for row in read_attempts(store).values() if row.config is not None]
    if not configs:
        raise click.ClickException("The store has no recorded scan attempts")
    families, per_task = summarize(store, manifest, tuple(configs[0]["skyrl"]["generator"]["scan_stages"]))
    click.echo(json.dumps({"model": configs[0]["inputs"]["model"]["identity"], "families": families}, indent=2))
    if output is not None:
        output.write_text("".join(json.dumps(row) + "\n" for row in per_task))


if __name__ == "__main__":
    main()
