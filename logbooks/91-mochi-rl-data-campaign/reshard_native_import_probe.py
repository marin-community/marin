# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check native imports with the GPU probe's exact Iris environment specification."""

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
from pathlib import Path

from cloud.iris.iris_backend import config_task_environment
from cloud.iris.launch_config import load_launch_config
from cloud.iris.runtime_environment import IRIS_TASK_IMAGE, MARINSKYRL_ACTIVATION_FILE, RuntimeProfile, task_setup_script
from cloud.iris.submission import submission_client
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import job_pb2
from rigging.secrets import SecretBehavior
from rigging.timing import Duration

HERE = Path("/Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count")
SOURCE = "a4dcc8a65b8130a0318ad7ebd702153decfc66b9"
ROOT = "/benfeuer/mochi-reshard-native-import-20261130-cpu"
REGISTRATION = "PENDING"
parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=("plan", "submit"), required=True)
args = parser.parse_args()
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == SOURCE
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
operator = importlib.util.spec_from_file_location("campaign_operator", HERE.parent / "launch-one-issue91.py")
ops = importlib.util.module_from_spec(operator)
operator.loader.exec_module(ops)
approved = ops.campaign_secret_environment()
os.environ.update(approved)
cfg = load_launch_config(HERE / "726-reshard-submission-source.yaml")
env = {k: v for k, v in config_task_environment(cfg).items() if k not in approved}
env.update(
    GIT_COMMIT=SOURCE,
    PYTHONPATH="/app:/app/vendor/skyrl:/app/vendor/skyrl/skyrl-train:/app/vendor/skyrl/skyrl-gym:/app/vendor/harbor/src",
)
secret_names = ("CW_KEY_ID", "CW_KEY_SECRET", "HF_TOKEN", "WANDB_API_KEY")
setup = task_setup_script(RuntimeProfile.MEGATRON)
module = "experiments.post_training.long_loop.optimizer_reshard_probe"
imports = "; ".join(
    [
        "import importlib, json, platform, sys",
        f"importlib.import_module({module!r})",
        "importlib.import_module('experiments.post_training.long_loop.optimizer_reshard_worker')",
        "importlib.import_module('experiments.post_training.long_loop.snowball_ray_replica_probe')",
        "print(json.dumps(dict(native_import_check='passed', python=sys.executable, "
        "version=platform.python_version(), architecture=platform.machine())))",
    ]
)
command = [
    "bash",
    "-lc",
    f"set -euo pipefail; source {shlex.quote(MARINSKYRL_ACTIVATION_FILE)}; cd /app; "
    + shlex.join(["python", "-m", module, "--help"])
    + "; "
    + shlex.join(["python", "-c", imports]),
]
probe_plan = json.loads((HERE / "optimizer-reshard-convert-r2/plan.json").read_text())
assert probe_plan["task_image"] == IRIS_TASK_IMAGE
assert probe_plan["source"] == SOURCE and probe_plan["env_names"] == sorted(env)
assert probe_plan["secret_names"] == list(secret_names)
plan = dict(
    root=ROOT,
    source=SOURCE,
    registration=REGISTRATION,
    task_image=IRIS_TASK_IMAGE,
    extras=["gpu"],
    setup_scripts=[setup],
    command=command,
    env_names=sorted(env),
    secret_names=list(secret_names),
    priority="INTERACTIVE",
    cpu=8,
    memory="32GiB",
    disk="64GB",
    timeout_seconds=2700,
    replicas=1,
    gpu=0,
    checkpoint_access=False,
)
out = HERE / "reshard-native-import-cpu"
out.mkdir(exist_ok=True)
if args.phase == "plan":
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan))
    raise SystemExit(0)
if REGISTRATION == "PENDING":
    raise RuntimeError("Await exact-root coordinator registration")
assert json.loads((out / "plan.json").read_text()) == plan
if (out / "attempt.json").exists():
    raise RuntimeError("Attempt exists; reconcile before retry")
listing = subprocess.run(
    ["uv", "run", "--no-sync", "iris", "--cluster=cw-us-east-08a", "job", "list", "--prefix", ROOT],
    check=True,
    capture_output=True,
    text=True,
)
assert "No jobs found." in listing.stdout
(out / "absence.txt").write_text(listing.stdout)
(out / "attempt.json").write_text(json.dumps(plan, indent=2) + "\n")
with submission_client(str(Path.home() / ".config/marin/clusters/cw-us-east-08a.yaml"), None, None, Path.cwd()) as (
    client,
    pin,
):
    assert pin is None
    job = client.submit(
        entrypoint=Entrypoint.from_command(*command),
        name=ROOT.rsplit("/", 1)[1],
        task_image=IRIS_TASK_IMAGE,
        container_profile="CONTAINER_PROFILE_PRIVILEGED",
        resources=ResourceSpec(cpu=8, memory="32GiB", disk="64GB"),
        environment=EnvironmentSpec(
            env_vars=env,
            secrets={k: approved[k] for k in secret_names},
            secret_behavior=SecretBehavior.ISOLATE,
            extras=["gpu"],
            setup_scripts=[setup],
        ),
        replicas=1,
        max_retries_failure=0,
        max_retries_preemption=0,
        max_task_failures=0,
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        timeout=Duration.from_seconds(2700),
    )
    assert str(job.job_id) == ROOT
    (out / "receipt.json").write_text(json.dumps({**plan, "job_id": str(job.job_id)}, indent=2) + "\n")
    print(str(job.job_id))
