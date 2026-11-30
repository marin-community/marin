# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate original mix028 native45 through the canonical frozen Micro210 coordinator."""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fray.iris_backend import FrayIrisClient
from iris.cli.connect import open_iris_client
from marin.rl.cli import _coordinator_request
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.evaluation.micro210 import ServingProfileName, micro210_step
from experiments.evaluation.micro210_policy import Micro210Model

HERE = Path("/Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count")
SOURCE = "a73434a70cd94a8ee26a198e457af9fc90d335b9"
REGISTERED = "c015256f363232cf10cf73722e420e52"
p = argparse.ArgumentParser()
p.add_argument("--phase", choices=("plan", "submit"), required=True)
a = p.parse_args()
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == SOURCE
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
version, step = "2026.11.28.726", 45
root = "/benfeuer/mochi-mix028-early-micro210-45-20261130"
policy = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/rl-data-campaign/v2-mix-028/2026.11.28.726/exports/global_step_45/policy"
out = HERE / "canonical-mix028-native45"
out.mkdir(exist_ok=True)
export = json.loads((HERE / "mix028-early-export-45/receipt.json").read_text())
export_state = subprocess.run(
    ["uv", "run", "--no-sync", "iris", "--cluster=cw-us-east-08a", "job", "describe", export["root"]],
    check=True,
    capture_output=True,
    text=True,
)
(out / "export-state.txt").write_text(export_state.stdout)
if "State: succeeded" not in export_state.stdout:
    raise RuntimeError("Export must succeed before freezing and submitting Micro210")
spec = importlib.util.spec_from_file_location("campaign_eval_ops", HERE.parent / "failover-evals/submit-eval.py")
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)
ops.HERE = HERE / "early-eval-snapshots"
ops.REGIONAL_BASE = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/early-eval-admission"
operator = ops.campaign_operator()
env = dict(os.environ)
env.update(operator.campaign_secret_environment())
env["JUDGE_API_KEY"] = env["TOGETHER_API_KEY"]
env.update(
    DAYTONA_TARGET="us",
    GIT_COMMIT=SOURCE,
    MARIN_PREFIX="s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop",
    MARIN_TEMP_PREFIX="s3://marin-us-east-08a/tmp",
)
os.environ.update(env)
configure_coreweave_s3()
manifest = (StoragePath(policy) / ".marinskyrl-model-manifest.json").read_bytes()
manifest_sha = hashlib.sha256(manifest).hexdigest()
name = "rl-data-campaign/v2-mix-028/micro210-step-45"
command = [
    "python",
    "-m",
    "experiments.evaluation.micro210",
    "--model-uri",
    policy,
    "--model-manifest-sha256",
    manifest_sha,
    "--model-manifest-filename",
    ".marinskyrl-model-manifest.json",
    "--tokenizer-uri",
    "marin-community/marin-tokenizer-tools",
    "--tokenizer-revision",
    "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09",
    "--name",
    name,
    "--version",
    version,
    "--serving-profile",
    "mochi-gb200-cw-us-east-08a-v2",
]
old = dict(policy=policy, manifest_sha256=manifest_sha, command=command, step=step)
model = Micro210Model(
    old["policy"],
    "sha256:" + old["manifest_sha256"],
    "marin-community/marin-tokenizer-tools",
    "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09",
)
command = old["command"]
name = command[command.index("--name") + 1]
version = command[command.index("--version") + 1]
step = micro210_step(
    model,
    name=name,
    version=version,
    serving_profile=ServingProfileName.MOCHI_GB200_V2,
    model_manifest_filename=".marinskyrl-model-manifest.json",
)
cluster, request = _coordinator_request(
    [step], "experiments.evaluation.micro210", tuple([*command[3:], "--run"]), Path.cwd(), env
)
backend_names = ("CW_KEY_ID", "CW_KEY_SECRET", "WANDB_API_KEY")
if any(not env.get(key) for key in backend_names):
    raise RuntimeError("Required regional storage/tracking credentials are unavailable")
request = replace(
    request,
    name=root.rsplit("/", 1)[1],
    environment=replace(
        request.environment, secrets={**request.environment.secrets, **{key: env[key] for key in backend_names}}
    ),
)
assert "MARIN_RL_COORDINATOR_GRAPH" in request.environment.env_vars
assert "JUDGE_API_KEY" in request.environment.secrets
plan = dict(
    root=root,
    run="mix028-native45",
    source=SOURCE,
    step=old["step"],
    policy=old["policy"],
    manifest_sha256=old["manifest_sha256"],
    module="experiments.evaluation.micro210",
    argv=[*command[3:], "--run"],
    cluster_config=cluster,
    target_cluster=request.resources.target_cluster,
    container_profile=request.resources.container_profile,
    cpu=request.resources.cpu,
    ram=request.resources.ram,
    disk=request.resources.disk,
    timeout=str(request.timeout),
    secret_names=sorted(request.environment.secrets),
    env_names=sorted(request.environment.env_vars),
    coordinator_builder="marin.rl.cli._coordinator_request",
    submitter="FrayIrisClient.submit",
    registered_message=REGISTERED,
    training=False,
)
if a.phase == "plan":
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    print(
        json.dumps(
            {
                k: plan[k]
                for k in (
                    "root",
                    "cluster_config",
                    "target_cluster",
                    "container_profile",
                    "cpu",
                    "ram",
                    "disk",
                    "timeout",
                    "secret_names",
                )
            }
        )
    )
    raise SystemExit(0)
if not REGISTERED:
    raise RuntimeError("Await exact-root watchdog registration")
if (out / "attempt.json").exists():
    raise RuntimeError("Attempt exists; reconcile before retry")
assert json.loads((out / "plan.json").read_text()) == plan
listing = subprocess.run(
    ["uv", "run", "--no-sync", "iris", "--config=" + cluster, "job", "list", "--prefix", root],
    text=True,
    capture_output=True,
    check=True,
)
assert "No jobs found." in listing.stdout
(out / "absence.txt").write_text(listing.stdout)
registry = ops.protections("mix028-native45", version, operator, ops.snapshot_cover())
ops.purge("mix028-native45", version, registry)
receipt = {**plan, "snapshot_registry": registry, "attempt_est": datetime.now(ZoneInfo("America/New_York")).isoformat()}
(out / "attempt.json").write_text(json.dumps(receipt, indent=2))
with open_iris_client(config_file=Path(cluster), workspace=Path.cwd()) as client:
    handle = FrayIrisClient.from_iris_client(client).submit(request, adopt_existing=False)
job_id = str(handle.job_id)
if job_id != root:
    raise RuntimeError("Unexpected job identity; reconcile before retry: " + job_id)
receipt.update(job_id=job_id, accepted_est=datetime.now(ZoneInfo("America/New_York")).isoformat())
(out / "receipt.json").write_text(json.dumps(receipt, indent=2))
print(json.dumps({k: receipt[k] for k in ("root", "accepted_est", "step", "container_profile")}))
