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

from experiments.post_training import rl_compose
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
        facts = dict(
            reward=sum(row.reward for row in rows if row.valid),
            valid=sum(row.valid for row in rows),
            limited=sum(row.hit_limit for row in rows),
            did_not_submit=sum(row.outcome.status == GradeStatus.SUBMISSION_FAILURE for row in rows),
            loop_hit=sum(row.loop_hit is True for row in rows),
            loop_not_judged=sum(row.loop_hit is None for row in rows),
            infra_or_unavailable=sum(not row.valid for row in rows),
        )
        counts.update(facts)
        per_task.append(
            task.model_dump(include={"task_id", "task_digest", "family"})
            | facts
            | {
                "verdict": verdict,
                "rollouts": len(rows),
                "outcomes": Counter(row.outcome.status for row in rows),
                "stop_reasons": Counter(row.stop_reason for row in rows),
            }
        )
    for counts in summaries.values():
        counts["reward"] = counts["reward"] / counts["valid"] if counts["valid"] else None
        for key in ("limited", "did_not_submit", "loop_hit", "loop_not_judged", "infra_or_unavailable"):
            counts[key] = counts[key] / counts["rollouts"] if counts["rollouts"] else None
    return dict(summaries), per_task


@click.command()
@click.argument("store")
@click.option("--tasks", required=True)
@click.option("--output", type=click.Path(path_type=Path, dir_okay=False))
def main(store: str, tasks: str, output: Path | None) -> None:
    selection = rl_compose.selection_artifact(tasks if "@" in tasks else task_set_ref(tasks))
    if rl_compose.selection_summary(selection).get("harness_graded_datasets"):
        selection = rl_compose.native_swesmith_selection(selection)
    manifest = read_selection_manifest(selection.path())
    if manifest is None:
        raise click.ClickException("The locked selection has no manifest")
    attempts = read_attempts(store).values()
    latest = max((row for row in attempts if row.config is not None), key=lambda row: row.started_at or "", default=None)
    if latest is None or latest.config is None:
        raise click.ClickException("The store has no recorded scan attempts")
    config = latest.config
    recipe = config["skyrl"]
    generator = recipe["generator"]
    families, per_task = summarize(store, manifest, tuple(generator["scan_stages"]))
    keys = [key for key in rl_compose._SCAN_ROLLOUT_KEYS if key != "environment"]
    keys.append("environment.task_sessions.agent_harnesses")
    settings = {key: value for key in keys if (value := rl_compose.get_path(recipe, key)) is not rl_compose.MISSING}
    if "context_budget" not in settings:
        reply_tokens = generator["sampling_params"]["max_generate_length"]
        settings["context_budget"] = {
            "request_window_tokens": generator["max_input_length"] + reply_tokens,
            "serving_window_tokens": generator["engine_init_kwargs"]["max_model_len"],
            "max_new_tokens_per_turn": reply_tokens,
            "max_turns": generator["max_turns"],
        }
    launches = [
        row.model_dump(include={"attempt_id", "started_at", "vllm_version"})
        | (row.index.model_dump(include={"source_revision", "branch"}) if row.index is not None else {})
        for row in attempts
    ]
    model = config["inputs"]["model"]["identity"]
    report = {
        "model": model,
        "tasks": selection.version,
        "settings": settings,
        "launches": launches,
        "families": families,
    }
    click.echo(json.dumps(report, indent=2))
    if output is not None:
        output.write_text("".join(json.dumps(row) + "\n" for row in per_task))


if __name__ == "__main__":
    main()
