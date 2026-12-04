# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze, check and submit the IF synthesis relay job, only with receipts that name the frozen plan.

    uv run python -m experiments.post_training.if_synthesis.launch plan --launch DIR --tasks T --calibration C \
        --gate G --run NAME
    uv run python -m experiments.post_training.if_synthesis.launch check  --launch DIR
    uv run python -m experiments.post_training.if_synthesis.launch submit --launch DIR

``plan`` writes ``DIR/plan.json`` and prints its sha256; it does no S3 or cluster writes. ``submit``
refuses unless ``DIR/RINGTAIL-GO.json`` (``decision: GO``) and ``DIR/CPU-CLEAR.json`` (``decision: CLEAR``,
``ringtail_go_sha256`` = the GO file's sha256) both carry ``plan_sha256`` of the current ``plan.json`` and an
unexpired ``expires_utc``; the worktree must be clean at the planned commit and every pinned file unchanged.
It stages ``tasks.jsonl`` and ``calibration.jsonl`` with exclusive create, re-checks the receipts, then
submits one Iris CPU job (no retries, secrets isolated, existing job is an error).
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import fsspec
from fray.iris_backend import convert_constraints, convert_environment, convert_resources
from fray.types import ResourceConfig, create_environment
from iris.cli.connect import open_iris_client
from iris.cluster.types import Entrypoint
from iris.rpc import job_pb2
from rigging.secrets import SecretBehavior
from rigging.timing import Duration

from experiments.post_training.if_synthesis import job
from experiments.post_training.if_synthesis.job import OUTPUT_ROOT, source_hashes
from experiments.post_training.if_synthesis.relay import MODELS

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "lib/iris/config/cw-rno2a.yaml"
ASSETS = OUTPUT_ROOT + "assets/"
RESOURCES = {"cpu": 2, "ram": "8GiB", "disk": "16GiB", "timeout_hours": 6}
SLOTS_PER_ENDPOINT = 1
WORKERS = 12
K = 4


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def cw_fs():
    keys = {}
    for line in Path.home().joinpath("oa/marin/.env").read_text().splitlines():
        for name in ("CW_KEY_ID", "CW_KEY_SECRET"):
            for lead in (f"{name}=", f"export {name}="):
                if line.startswith(lead):
                    keys[name] = line[len(lead) :].strip().strip("'\"")
    return fsspec.filesystem(
        "s3",
        key=keys["CW_KEY_ID"],
        secret=keys["CW_KEY_SECRET"],
        client_kwargs={"endpoint_url": "https://cwobject.com"},
        config_kwargs={"s3": {"addressing_style": "virtual"}},
    ), keys


def glm_token() -> str:
    token = os.environ.get("GLM_BULK_TOKEN", "").strip()
    if token:
        return token
    res = subprocess.run(
        ["gcloud", "secrets", "versions", "access", "latest", "--project=hai-gcp-models", "--secret=GLM_BULK_TOKEN"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError("GLM_BULK_TOKEN unavailable")
    return res.stdout.strip()


def call_cap(tasks: Path, calibration: Path) -> int:
    """Each attempt is one answer call plus at most one judge call; each calibration row turn is one judge call."""
    turns = sum(len(json.loads(line)["turns"]) for line in tasks.open())
    judged = sum(sum(m["role"] == "assistant" for m in json.loads(line)["messages"]) for line in calibration.open())
    return 2 * K * turns + judged


def write_plan(launch: Path, tasks: Path, calibration: Path, gate: Path, run: str) -> None:
    if git("status", "--porcelain", "--", "experiments/post_training/if_synthesis"):
        raise RuntimeError("if_synthesis has uncommitted changes")
    tasks_sha, calibration_sha = sha256_file(tasks), sha256_file(calibration)
    plan = {
        "job_name": f"if694-{run}",
        "cluster_config": str(CONFIG.relative_to(REPO)),
        "commit": git("rev-parse", "HEAD"),
        "source_hashes": source_hashes(),
        "tasks_sha256": tasks_sha,
        "tasks_uri": f"{ASSETS}{tasks_sha}/tasks.jsonl",
        "calibration_sha256": calibration_sha,
        "calibration_uri": f"{ASSETS}{calibration_sha}/calibration.jsonl",
        "review_gate_sha256": sha256_file(gate),
        "output": f"{OUTPUT_ROOT}{run}",
        "models": list(MODELS),
        "slots_per_endpoint": SLOTS_PER_ENDPOINT,
        "workers": WORKERS,
        "k": K,
        "call_cap": call_cap(tasks, calibration),
        "resources": RESOURCES,
    }
    launch.mkdir(parents=True, exist_ok=True)
    for src, name in ((tasks, "tasks.jsonl"), (calibration, "calibration.jsonl"), (gate, "REVIEW-GATE.md")):
        dest = launch / name
        if dest.exists() and dest.read_bytes() != src.read_bytes():
            raise RuntimeError(f"{dest} exists with other content")
        dest.write_bytes(src.read_bytes())
    (launch / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(
        json.dumps(
            {"plan_sha256": sha256_file(launch / "plan.json"), "call_cap": plan["call_cap"], "commit": plan["commit"]}
        )
    )


def approve(launch: Path, now: datetime.datetime | None = None) -> tuple[dict, str]:
    """Return the plan and its sha256 when both receipts authorize it and every pin still holds."""
    plan_sha = sha256_file(launch / "plan.json")
    plan = json.loads((launch / "plan.json").read_text())
    now = now or datetime.datetime.now(datetime.UTC)
    prior = None
    for name, decision, link in (("RINGTAIL-GO.json", "GO", None), ("CPU-CLEAR.json", "CLEAR", "ringtail_go_sha256")):
        record = json.loads((launch / name).read_text())
        if record.get("decision") != decision or record.get("plan_sha256") != plan_sha:
            raise ValueError(f"{name} does not authorize this plan")
        if link and record.get(link) != prior:
            raise ValueError("CLEAR references another GO")
        if datetime.datetime.fromisoformat(record["expires_utc"].replace("Z", "+00:00")) <= now:
            raise ValueError(f"{name} expired")
        prior = sha256_file(launch / name)
    if git("rev-parse", "HEAD") != plan["commit"] or git(
        "status", "--porcelain", "--", "experiments/post_training/if_synthesis"
    ):
        raise ValueError("worktree is not clean at the planned commit")
    if source_hashes() != plan["source_hashes"]:
        raise ValueError("if_synthesis sources changed")
    if (
        sha256_file(launch / "tasks.jsonl") != plan["tasks_sha256"]
        or sha256_file(launch / "calibration.jsonl") != plan["calibration_sha256"]
        or sha256_file(launch / "REVIEW-GATE.md") != plan["review_gate_sha256"]
    ):
        raise ValueError("tasks, calibration rows or review gate changed")
    if plan["call_cap"] != call_cap(launch / "tasks.jsonl", launch / "calibration.jsonl") or plan["models"] != list(
        MODELS
    ):
        raise ValueError("call cap or model allowlist changed")
    return plan, plan_sha


def preflight(fs, plan: dict, *, staged: bool) -> None:
    res = subprocess.run(
        [
            str(Path(sys.executable).parent / "iris"),
            "--config",
            str(CONFIG),
            "job",
            "list",
            "--prefix",
            "/karan/" + plan["job_name"],
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
        cwd=str(REPO),
    )
    if res.returncode != 0:
        raise RuntimeError("iris job list failed")
    if plan["job_name"] in res.stdout:
        raise RuntimeError("job already exists")
    if fs.exists(plan["output"]) and fs.find(plan["output"]):
        raise RuntimeError("output prefix is not empty")
    if staged:
        for uri, sha in (
            (plan["tasks_uri"], plan["tasks_sha256"]),
            (plan["calibration_uri"], plan["calibration_sha256"]),
        ):
            with fs.open(uri, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != sha:
                    raise RuntimeError(f"staged {uri.rsplit('/', 1)[-1]} differs")
    glm_token()
    print(json.dumps({"preflight": "OK", "job": plan["job_name"], "output": plan["output"], "staged": staged}))


def stage(fs, launch: Path, plan: dict) -> None:
    for uri, name in ((plan["tasks_uri"], "tasks.jsonl"), (plan["calibration_uri"], "calibration.jsonl")):
        if fs.exists(uri):
            continue  # preflight(staged=True) verifies its bytes
        with fs.open(uri, "xb") as out:
            out.write((launch / name).read_bytes())


def submit(launch: Path) -> None:
    plan, _ = approve(launch)
    fs, keys = cw_fs()
    preflight(fs, plan, staged=False)
    stage(fs, launch, plan)
    preflight(fs, plan, staged=True)
    plan, plan_sha = approve(launch)
    secrets = {"GLM_BULK_TOKEN": glm_token(), "CW_KEY_ID": keys["CW_KEY_ID"], "CW_KEY_SECRET": keys["CW_KEY_SECRET"]}
    r = plan["resources"]
    resources = ResourceConfig.with_cpu(cpu=r["cpu"], ram=r["ram"], disk=r["disk"], preemptible=False)
    env_vars = {
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    environment = create_environment(
        workspace=str(REPO), extras=["cpu"], env_vars=env_vars, secrets=secrets, secret_behavior=SecretBehavior.ISOLATE
    )
    os.chdir(REPO)
    with open_iris_client(config_file=CONFIG, workspace=REPO) as client:
        handle = client.submit(
            entrypoint=Entrypoint.from_callable(job.run, plan, plan_sha),
            name=plan["job_name"],
            resources=convert_resources(resources),
            environment=convert_environment(environment),
            constraints=convert_constraints(resources),
            timeout=Duration.from_hours(r["timeout_hours"]),
            scheduling_timeout=Duration.from_hours(1),
            max_retries_failure=0,
            max_retries_preemption=0,
            existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR,
        )
    print(json.dumps({"job": str(handle.job_id), "plan_sha256": plan_sha, "gpu": 0}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("plan", "check", "submit"))
    ap.add_argument("--launch", type=Path, required=True)
    ap.add_argument("--tasks", type=Path)
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--gate", type=Path)
    ap.add_argument("--run", required=False)
    args = ap.parse_args()
    if args.action == "plan":
        write_plan(args.launch, args.tasks, args.calibration, args.gate, args.run)
    elif args.action == "check":
        plan = json.loads((args.launch / "plan.json").read_text())
        preflight(cw_fs()[0], plan, staged=False)
    else:
        submit(args.launch)


if __name__ == "__main__":
    main()
