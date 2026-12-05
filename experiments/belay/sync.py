# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep the Belay page current: Belay's Iris runs and their W&B progress, the registry's results, and storage use.

    uv run python -m experiments.belay sync

The Loom watch runs one pass before every queue check, so the page stays current with no long-running process; the
local demo runs the same pass on a loop. Every pass ends with the app's heartbeat (``agent/tick``), which also turns
newly finished runs into events and re-offers approved work no session has taken.
"""

import datetime
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import s3fs
import wandb

from experiments.belay.branch import git
from experiments.belay.config import CONFIG, COREWEAVE_S3_ENDPOINT
from experiments.belay.page import (
    ESCALATED,
    TERMINAL_RUN_STATES,
    WITHDRAWABLE_STATES,
    call,
    gh_api,
    mark_reviewed,
    page_state,
    session_credentials,
    withdrawal_requested,
)
from experiments.belay.registry_entry import reset_registry_checkout
from experiments.belay.submit import iris_jobs, job_started

logger = logging.getLogger("belay.sync")

STORAGE_INTERVAL = datetime.timedelta(hours=1)
# Ideas decided this recently get 👀 (again, harmlessly) on each pass; well past the watch interval.
REVIEW_REACTION_WINDOW = datetime.timedelta(days=1)
UNDECIDED_STATES = ("pending", "dismissed")
WANDB_PATH = CONFIG.wandb_project
STORAGE_BUCKET = "marin-us-east-02a"
# Data Belay (experiments/data_belay) launches through the Belay Track command, so its runs land under the same root.
# They are not Belay's, so storage use leaves them out.
DATA_BELAY_RUN_PREFIX = "runs/dbelay-"
PLACEHOLDER_BPB_RATIO = "0.4147"


def _run_state(coord: str, train: str | None) -> str:
    if coord in ("pending", "running") and train is not None:
        return train
    if coord == "running":
        return "pending"  # the coordinator is up; the training job is not placed yet
    return coord


def registry_results(registry_dir: Path) -> tuple[str, dict]:
    """The registry checkout's HEAD and its ``registry build`` output (the public page's results data)."""
    revision = git(registry_dir, "rev-parse", "HEAD")
    built = subprocess.run(
        [
            sys.executable,
            str(registry_dir / "experiments/belay/registry.py"),
            "build",
            "--placeholder-bpb-ratio",
            PLACEHOLDER_BPB_RATIO,
            "--default-author",
            CONFIG.default_author,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return revision, json.loads(built)


def is_belay_file(relative_path: str) -> bool:
    """Whether a file under the Belay output root belongs to Belay rather than to a Data Belay run."""
    return not relative_path.startswith(DATA_BELAY_RUN_PREFIX)


def run_total_steps(config: dict) -> int | None:
    """The step a run stops at, from its W&B config: stop_after_steps, else the trainer's num_train_steps."""
    trainer = config.get("trainer", {}).get("trainer", {})
    return config.get("stop_after_steps") or trainer.get("num_train_steps")


@dataclass(frozen=True)
class IrisRun:
    """A Belay run as Iris lists it: its coordinator job, its training job (once placed) and their joint state."""

    job_id: str
    train_id: str | None
    state: str
    submitted_at: str


def iris_runs() -> dict[str, IrisRun]:
    """Every Belay run on Iris, by run name, from its coordinator job and its training child."""
    coords, trains = {}, {}
    for job in iris_jobs():
        parts = job.job_id.strip("/").split("/")
        if len(parts) == 2 and parts[1].endswith("-coord"):
            coords[parts[1].removesuffix("-coord")] = job
        elif len(parts) == 3 and parts[1].endswith("-coord"):
            trains[parts[1].removesuffix("-coord")] = job
    runs = {}
    for name, coord in coords.items():
        train = trains.get(name)
        state = _run_state(coord.state, None if train is None else train.state)
        runs[name] = IrisRun(coord.job_id, None if train is None else train.job_id, state, coord.submitted_at)
    return runs


def light_sync(reap: bool) -> dict:
    """The dispatch watch's minute check: report each run the page still shows live that Iris shows ended (which
    queues its run_finished event), then return what dispatch needs: the queued event ids, whether a session is
    running, and whether dispatch is on. Iris only: no W&B, storage, registry or GitHub, which the full sync does.
    ``reap`` (the caller found no live Belay session in Loom) first marks any session the page shows running as lost,
    queueing its events again."""
    reaped = call("agent/sessions/reap", {})["lost"] if reap else []
    state = call("agent/state")
    live = {r["name"] for r in state["runs"] if r["state"] not in TERMINAL_RUN_STATES}
    ended = []
    if live:
        runs = iris_runs()
        ended = [
            {"name": name, "job_id": run.job_id, "state": run.state, "nodes": 1, "submitted_at": run.submitted_at}
            for name, run in runs.items()
            if name in live and run.state in TERMINAL_RUN_STATES
        ]
    if ended:
        call("agent/sync/runs", {"runs": ended})
        state = call("agent/state")
    return {
        "reaped": reaped,
        "ended": [r["name"] for r in ended],
        "queued_event_ids": [e["id"] for e in state["queued"]],
        "session_active": any(s["state"] == "running" for s in state["sessions"]),
        "dispatch_enabled": state["settings"]["dispatch_enabled"],
    }


class Watcher:
    """One pass (``tick``) reports Belay's Iris runs with their W&B progress, the registry's results when the registry
    branch moved, and storage use at most hourly. ``token`` is the local demo's service token; on Marina the caller's
    login authorizes the ``agent/`` routes."""

    def __init__(self, registry_dir: Path, token: str | None, storage_at: datetime.datetime | None = None) -> None:
        self.registry_dir = registry_dir
        self.token = token
        self.final: dict[str, dict] = {}
        self.storage_at = storage_at
        self.wandb = wandb.Api()

    def _wandb(self, name: str) -> dict:
        try:
            run = self.wandb.run(f"{WANDB_PATH}/{name}")
        except (wandb.errors.CommError, ValueError):
            return {}
        loss = run.summary.get("eval/paloma/macro_loss")
        return {
            "step": run.summary.get("_step"),
            "total_steps": run_total_steps(run.config),
            "loss": float(loss) if loss is not None else None,
            "wandb_url": run.url,
            "finished": run.state == "finished",
        }

    def runs(self) -> list[dict]:
        self.wandb = wandb.Api()  # a fresh client per tick: Api caches each Run it has loaded
        reports = []
        for name, run in iris_runs().items():
            job_id, train_id, state, submitted_at = run.job_id, run.train_id, run.state, run.submitted_at
            report = {
                "name": name,
                "job_id": job_id,
                "state": state,
                "nodes": 1,
                "total_steps": None,
                "submitted_at": submitted_at,
            }
            if name in self.final:
                report.update(self.final[name])
            elif state != "pending":
                progress = self._wandb(name)
                # Iris calls the training job running once it is queued; until its task gets a node (the cluster's
                # scheduler can hold it for hours when the cluster is full) the run has not started. A run with W&B
                # steps has, so only those without are asked about.
                if state == "running" and progress.get("step") is None and not job_started(train_id or job_id):
                    report["state"] = "pending"
                report.update({k: v for k, v in progress.items() if k != "finished"})
                if state == "succeeded" and progress.get("finished") and progress.get("loss") is not None:
                    self.final[name] = {k: v for k, v in progress.items() if k != "finished"}
            reports.append(report)
        return reports

    def storage(self) -> tuple[int, int] | None:
        now = datetime.datetime.now(datetime.UTC)
        if self.storage_at is not None and now - self.storage_at < STORAGE_INTERVAL:
            return None
        fs = s3fs.S3FileSystem(
            key=os.environ["CW_KEY_ID"],
            secret=os.environ["CW_KEY_SECRET"],
            endpoint_url=COREWEAVE_S3_ENDPOINT,
            config_kwargs={"s3": {"addressing_style": "virtual"}},
        )
        prefix = f"{STORAGE_BUCKET}/marin/{CONFIG.output_root.rsplit('/', 1)[0]}/"  # the launcher writes under marin/
        files = [f for path, f in fs.find(prefix, detail=True).items() if is_belay_file(path.removeprefix(prefix))]
        self.storage_at = now
        return sum(f["size"] for f in files), len(files)

    def upload_registry(self) -> None:
        """Rebuild and upload the registry's results when the registry checkout moved."""
        head = git(self.registry_dir, "rev-parse", "HEAD")
        if call("agent/registry", token=self.token)["revision"] == head:
            return
        revision, data = registry_results(self.registry_dir)
        call("agent/registry", {"revision": revision, "data": data}, token=self.token)
        logger.info("uploaded registry results at %s (%d ideas)", revision[:10], len(data["ideas"]))

    def tick(self, upload_registry: bool = True, note: str | None = None) -> None:
        """Report runs, registry results (unless ``upload_registry`` is off: the checkout could not be refreshed) and
        storage to the page; ``note`` is recorded as the watcher's error, for the page to show."""
        error = note
        try:
            if upload_registry:
                self.upload_registry()
        except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
            error = f"registry: {e}"
        reports = self.runs()
        call("agent/sync/runs", {"runs": reports}, token=self.token)
        storage = None
        try:
            storage = self.storage()
        except (OSError, KeyError) as e:
            error = f"storage: {e}"
        nodes = sum(r["nodes"] for r in reports if r["state"] == "running")
        body = {"nodes_in_use": nodes, "error": error}
        if storage is not None:
            body.update(storage_bytes=storage[0], storage_objects=storage[1])
        call("agent/tick", body, token=self.token)
        logger.info("tick: %d runs, %d nodes running%s", len(reports), nodes, f", {error}" if error else "")


def sync() -> None:
    """One watch pass against the configured page: reap sessions earlier passes left running, then report runs,
    results and storage (measured only when the page's last measurement is an hour old)."""
    reap_sessions()
    refreshed = True
    try:
        notes = reset_registry_checkout()  # stray edits it kept are worth a look, so the page shows them
    except (subprocess.CalledProcessError, SystemExit) as failure:
        refreshed, notes = False, [f"registry checkout: {failure}; runs and storage are still reported"]
    for note in notes:
        print(note)
    measured = call("agent/state")["watcher"]["storage_at"]
    storage_at = None if measured is None else datetime.datetime.fromisoformat(measured)
    Watcher(CONFIG.registry_checkout, token=None, storage_at=storage_at).tick(refreshed, "; ".join(notes) or None)
    relay_intake()  # first: the app approves trusted submitters' new comments as it receives them
    relay_withdrawals()
    react_to_reviewed()


# Accounts whose #9514 comments are not suggestions: Belay's own bot and Loom's.
INTAKE_BOTS = frozenset({"marin-belay-bot", "loom-oa-dev[bot]"})
# How many of #9514's newest suggestions the admin page lists.
INTAKE_LISTED = 30
# GitHub serves at most this many comments per page.
GITHUB_PAGE = 100


def newest_suggestions(comments: list[dict], limit: int = INTAKE_LISTED) -> list[dict]:
    """The newest ``limit`` comments by people, newest first, in the shape the app stores (GitHub's oldest-first
    comments in)."""
    people = [c for c in comments if c["user"]["type"] != "Bot" and c["user"]["login"] not in INTAKE_BOTS]
    return [
        {
            "comment_id": str(c["id"]),
            "author": c["user"]["login"],
            "body": c["body"],
            "url": c["html_url"],
            "posted_at": c["created_at"],
        }
        for c in reversed(people[-limit:])
    ]


def relay_intake() -> None:
    """Upload #9514's newest suggestions to the app for the admin page, read with this pass's GitHub identity: the app
    holds no GitHub credentials, and a browser reading GitHub anonymously hits its rate limit."""
    issue = f"repos/{CONFIG.repository}/issues/{CONFIG.intake_issue}"
    pages = max(1, -(-json.loads(gh_api([issue]))["comments"] // GITHUB_PAGE))
    comments = []
    for page in range(max(1, pages - 1), pages + 1):  # the last two pages hold the newest suggestions
        comments += json.loads(gh_api([f"{issue}/comments?per_page={GITHUB_PAGE}&page={page}"]))
    suggestions = newest_suggestions(comments)
    call("agent/intake", {"comments": suggestions})
    print(f"relayed {len(suggestions)} #{CONFIG.intake_issue} suggestion(s) to the admin page")


def reap_sessions() -> None:
    """Mark every session the page still shows running as lost and queue its events again. Loom runs one watch pass
    at a time and each Belay session is a watch pass, so when a pass starts any running session has ended without
    reporting (its agent stopped, or Loom ended it). Only the watch pass runs sync, never a session."""
    if session_credentials() is not None:
        raise SystemExit("refusing: sync belongs to the watch pass; inside a session it would reap that session")
    for session_id in call("agent/sessions/reap", {})["lost"]:
        print(f"session {session_id} ended without reporting; its events are queued again")


def relay_withdrawals() -> None:
    """Relay each submitter's 👎 on their own #9514 suggestion to the app, which closes an idea nothing has started and
    escalates a planned or running one to a maintainer. Ideas already closed or escalated are skipped."""
    for idea in page_state().ideas:
        if idea.state not in WITHDRAWABLE_STATES or (idea.note or "").startswith(ESCALATED):
            continue
        if withdrawal_requested(idea):
            state = call(f"agent/ideas/{idea.id}/withdraw", {"author": idea.author})["state"]
            print(f"idea {idea.id}: {idea.author} asked to withdraw it; now {state}")


def react_to_reviewed() -> None:
    """Mark each #9514 suggestion a maintainer approved or declined with 👀: the app holds no GitHub credentials, so a
    decision made on the admin page shows on GitHub at the next pass."""
    state = page_state()
    since = datetime.datetime.now(datetime.UTC) - REVIEW_REACTION_WINDOW
    for idea in state.ideas:
        if idea.origin != "intake" or idea.state in UNDECIDED_STATES:
            continue
        if datetime.datetime.fromisoformat(idea.updated_at) < since:
            continue
        mark_reviewed(idea, github_posting=state.github_posting)
