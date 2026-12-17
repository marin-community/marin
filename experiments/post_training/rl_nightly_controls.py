# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run nightly control cohorts through each model's regular launcher."""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from finestore.rl.rl_progress import TRACKED_PRESETS, ControlHealth, completed_controls
from iris.cli.connect import open_iris_client
from iris.client.client import IrisClient
from iris.cluster.backends.k8s.tasks import POD_DELETED_TERMINAL_REASON
from iris.cluster.client.job_info import resolve_job_user
from iris.cluster.types import JobCategory, JobName
from iris.resources.state import JobState, TaskState, is_job_finished
from marin.execution.remote import sanitize_job_name
from marin.rl.skyrl import IRIS_HUB_CLUSTER_CONFIG
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training import rl, rl_compose, rl_gate, rl_index, rl_publication
from experiments.post_training.mochi_rl import MOCHI
from experiments.post_training.rl_presets import Preset
from experiments.post_training.snowball_rl import SNOWBALL

_TABLES = {table.model: table for table in (SNOWBALL, MOCHI)}
_ACTIVE_STATES = (JobState.PENDING, JobState.BUILDING, JobState.RUNNING)
_DEFAULT_STATE_DIR = "s3://marin-us-east-08a/marin/ci/rl-controls/pending"


def _active_jobs(client: IrisClient, prefix: str) -> set[JobName]:
    return {job.job_id for state in _ACTIVE_STATES for job in client.list_jobs(state=state, prefix=prefix)}


def select_presets(selection: str) -> list[tuple[str, Preset]]:
    gated = {
        f"{table.model}/{preset.name}": (table.model, preset)
        for table in _TABLES.values()
        for preset in table.presets
        if preset.gated
    }
    selected = set()
    for token in selection.split():
        matches = {key for key, (model, _) in gated.items() if token == key or token == model}
        if not matches:
            raise ValueError(f"Unknown or ungated RL preset: {token!r}")
        selected.update(matches)
    return [value for key, value in gated.items() if not selected or key in selected]


def dispatch_comment(event_path: Path, workflow_id: int) -> None:
    event = json.loads(event_path.read_text())
    command = event["comment"]["body"].split(maxsplit=1)
    if not command or command[0] != "/rl-controls" or "pull_request" not in event["issue"]:
        return
    repository = f"repos/{os.environ['GITHUB_REPOSITORY']}"
    number = event["issue"]["number"]
    login = event["comment"]["user"]["login"]
    # The 2026-03-10 dispatch API returns the run ID and links in its response.
    api = ["gh", "api", "-H", "Accept: application/vnd.github+json", "-H", "X-GitHub-Api-Version: 2026-03-10"]
    try:
        pull = json.loads(subprocess.check_output([*api, f"{repository}/pulls/{number}"]))
        if pull["merged"] is not True:
            raise ValueError("RL controls require a merged pull request")
        permission = json.loads(subprocess.check_output([*api, f"{repository}/collaborators/{login}/permission"]))
        if permission["permission"] not in {"write", "admin"}:
            raise ValueError("RL controls require repository write permission")
        if len(command) != 2:
            raise ValueError("Provide at least one model or model/preset after /rl-controls")
        selection = command[1]
        select_presets(selection)
    except json.JSONDecodeError:
        raise
    except ValueError as error:
        reply = f"🤖 <code>{escape(str(error))}</code>"
    else:
        response = subprocess.check_output(
            [*api, "-X", "POST", f"{repository}/actions/workflows/{workflow_id}/dispatches", "--input", "-"],
            input=json.dumps({"ref": "main", "inputs": {"controls": "true", "presets": selection}}).encode(),
        )
        if not response:
            raise RuntimeError("GitHub dispatch returned no run details")
        reply = f"🤖 [RL control run]({json.loads(response)['html_url']})"
    subprocess.check_output([*api, f"{repository}/issues/{number}/comments", "-f", f"body={reply}"])


def _was_interrupted(client: IrisClient, state: str | None, job_id: str | None) -> bool:
    if state not in (JobState.WORKER_FAILED, JobState.KILLED) or job_id is None:
        return False
    name = JobName.from_wire(job_id)
    try:
        job = client.job_status(name)
        if job.task_state_counts.get(TaskState.FAILED):
            return False
        return bool(job.task_state_counts.get(TaskState.PREEMPTED)) or any(
            attempt.terminal_reason == POD_DELETED_TERMINAL_REASON
            for task in client.list_tasks(name)
            for attempt in task.attempts
            if attempt.attempt_number == task.current_attempt_number
        )
    except ConnectError as error:
        if error.code != Code.NOT_FOUND:
            raise
        # Iris can prune job history before publication recovers.
        return False


def _run_controls(batch: str, selected: Sequence[tuple[str, Preset]], state_dir: StoragePath, *, nightly: bool) -> int:
    configure_coreweave_s3()
    failed = False
    blocked = set()
    failed_presets = set()
    health = {}
    now = datetime.now(UTC) if nightly else None
    owner = resolve_job_user()
    with open_iris_client(config_file=Path(IRIS_HUB_CLUSTER_CONFIG), workspace=rl_compose.REPO_ROOT) as client:
        for model, preset in select_presets(""):
            target = (model, preset.name)
            path = state_dir / f"{model}-{preset.name}.json"
            try:
                try:
                    submission = rl_publication.ControlSubmission.model_validate_json(path.read_text())
                except FileNotFoundError:
                    continue
                description = TRACKED_PRESETS[target]
                health[target] = ControlHealth(
                    model=model,
                    preset=preset.name,
                    pending=1,
                    description=description.purpose,
                    summary=description.summary,
                )
                job = JobName.from_wire(submission.job)
                try:
                    state = client.job_state(job)
                except ConnectError as error:
                    if error.code != Code.NOT_FOUND:
                        raise
                    state = None
                if state is not None and not is_job_finished(state):
                    blocked.add(target)
                    published = {}
                    for output in submission.outputs:
                        rl_publication.publish_running(output, preset, _TABLES[model], submission.job, None, published)
                    continue
                result = rl_publication.publish_runs(
                    submission.outputs,
                    preset,
                    table=_TABLES[model],
                    coordinator=submission.job,
                    interrupted=True,
                    allow_unprepared=True,
                    iris_client=client,
                )
                print(result.model_dump_json(), flush=True)
                if result.unserved_records:
                    raise RuntimeError(f"Publication remains pending for {submission.job}")
                check_coordinator = len(result.attempts) < len(submission.outputs)
                ineligible = False
                for attempt in result.ineligible_controls:
                    native = attempt.native.result
                    if native.state.is_terminal:
                        ineligible |= not _was_interrupted(client, native.iris_job_state, native.iris_job_id)
                    else:
                        check_coordinator = True
                if ineligible or (check_coordinator and not _was_interrupted(client, state, submission.job)):
                    failed_presets.add(target)
                path.rm()
                health[target].pending = 0
            except Exception as error:
                print(f"{model}/{preset.name}: {error}", file=sys.stderr)
                blocked.add(target)
                failed_presets.add(target)
        failed |= bool(failed_presets)
        if now is not None:
            mochi_presets = [preset for model, preset in selected if model == MOCHI.model]
            if mochi_presets:
                mochi_preset = mochi_presets[now.toordinal() % len(mochi_presets)]
                selected = [
                    (model, preset) for model, preset in selected if model != MOCHI.model or preset is mochi_preset
                ]
        records = rl_index.list_attempts()
        for model, preset in selected:
            key = (model, preset.name)
            description = TRACKED_PRESETS[key]
            entry = health.setdefault(
                key,
                ControlHealth(
                    model=model,
                    preset=preset.name,
                    pending=0,
                    description=description.purpose,
                    summary=description.summary,
                ),
            )
            entry.nightly_at = now
            status = "pending"
            try:
                target = f"{model}/{preset.name}"
                version = rl_gate.config_version(rl_gate.compose_preset(preset))
                entry.version = version
                if key in blocked:
                    print(f"Skipping {target}: pending record")
                    continue
                prefix = sanitize_job_name(rl.control_name_prefix(preset, _TABLES[model])) + "-"
                if _active_jobs(client, f"/{owner}/{prefix}"):
                    print(f"Skipping {target}: active coordinator")
                    entry.pending = 1
                    continue
                if nightly and model == MOCHI.model:
                    count = 1
                else:
                    cohort = completed_controls(records, model=model, preset=preset.name, version=version)
                    count = max(1, rl_gate.CONTROL_COUNT - len(cohort))
                path = state_dir / f"{model}-{preset.name}.json"
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        f"experiments.post_training.{model}_rl",
                        *("--preset", preset.name, "--control", batch, "--replicates", str(count)),
                        *("--control-handoff", str(path), "--version", rl_compose.RUN_ARTIFACT_VERSION, "--run"),
                        *("--tracking-category", JobCategory.CI_TESTING.value),
                    ],
                    check=False,
                )
                failed |= result.returncode != 0
                status = "failed" if result.returncode else "submitted"
                entry.pending = int(path.exists())
            except (ValueError, OSError, RuntimeError, ConnectError) as error:
                print(f"{model}/{preset.name}: {error}", file=sys.stderr)
                failed = True
                status = "failed"
            finally:
                entry.nightly_result = status if nightly else None
    for entry in health.values():
        if now is not None and (entry.model, entry.preset) in failed_presets:
            entry.nightly_at = now
            entry.nightly_result = "failed"
        rl_index.publish_control_health(entry)
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--batch", help="Unique schedule or dispatch identifier.")
    source.add_argument(
        "--comment-event", nargs=2, metavar=("EVENT", "WORKFLOW_ID"), help="GitHub comment event path and workflow ID."
    )
    parser.add_argument("--presets", default="", help="Space-separated models or model/preset selectors.")
    parser.add_argument("--nightly", action="store_true", help="Launch one Mochi control for the current UTC date.")
    parser.add_argument(
        "--state-dir",
        default=_DEFAULT_STATE_DIR,
        help="Shared directory for pending control batches.",
    )
    args = parser.parse_args()
    try:
        if args.comment_event is not None:
            event, workflow_id = args.comment_event
            dispatch_comment(Path(event), int(workflow_id))
            return 0
        selected = select_presets(args.presets)
    except ValueError as error:
        parser.error(str(error))
    if not args.state_dir:
        parser.error("--state-dir cannot be empty")
    return _run_controls(args.batch, selected, StoragePath(args.state_dir), nightly=args.nightly)


if __name__ == "__main__":
    sys.exit(main())
