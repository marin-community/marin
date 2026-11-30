# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the stopped mix028 run's original native45 without a training resume."""

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from cloud.iris.export_hf_checkpoint import (
    _export_job_spec,
    _training_export_request,
    _with_checkpoint_export_config,
    build_command,
)
from cloud.iris.launch import hugging_face_models
from cloud.iris.launch_config import load_launch_config, validate_launch_config
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

HERE = Path("/Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count")
SOURCE = "a73434a70cd94a8ee26a198e457af9fc90d335b9"
ROOT = "/benfeuer/mochi-mix028-early-export-45-20261130"
REGISTERED = "c015256f363232cf10cf73722e420e52"
STEP = 45
parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=("plan", "submit"), required=True)
args = parser.parse_args()
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == SOURCE
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
spec = importlib.util.spec_from_file_location("campaign_operator", HERE.parent / "launch-one-issue91.py")
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)
approved = ops.campaign_secret_environment()
os.environ.update(approved)
configure_coreweave_s3()
out = HERE / "mix028-early-export-45"
out.mkdir(exist_ok=True)
raw_config = yaml.safe_load((HERE / "726-original-resolved-launch.yaml").read_text())["config"]
source_config = out / "source-native-launch.yaml"
source_config.write_text(yaml.safe_dump(raw_config, sort_keys=False))
config = load_launch_config(source_config)
checkpoint_root = StoragePath(str(config.artifacts.checkpoint_root))
assert str(checkpoint_root).endswith("/v2-mix-028/2026.11.28.726/checkpoints")
assert int((checkpoint_root / "latest_ckpt_global_step.txt").read_text()) == STEP
for name in ("trainer_state.pt", "data.pt", "policy/metadata.json", "policy/.metadata"):
    assert (checkpoint_root / f"global_step_{STEP}" / name).exists(), name
request = dataclasses.replace(_training_export_request(config, STEP), hf_hub_repo_id=None)
export_spec = dataclasses.replace(
    _export_job_spec(config, request),
    no_wait=True,
    job_name=ROOT.rsplit("/", 1)[1],
    cluster="cw-us-east-08a",
    cluster_config="lib/iris/config/cw-us-east-08a.yaml",
    target_cluster="cw-us-east-08a",
    parent_cluster_config="lib/iris/config/marin.yaml",
    priority="production",
    memory="813GiB",
)
export_spec = _with_checkpoint_export_config(source_config, export_spec)
raw = Path(export_spec.launch_config_path).read_bytes()
launch = out / "launch.yaml"
launch.write_bytes(raw)
export = load_launch_config(launch)
validate_launch_config(export)
assert str(export.run.mode) == "checkpoint_export"
assert str(export.runtime.entrypoint) == "skyrl_train.entrypoints.checkpoint_export"
assert not hugging_face_models(export), "No large Mac staging"
assert not list(export.iris.excluded_nvlink_domains)
export_spec = dataclasses.replace(export_spec, launch_config_path=str(launch))
command = build_command(export_spec, forward_env=("CW_KEY_ID", "CW_KEY_SECRET", "HF_TOKEN", "WANDB_API_KEY"))
plan = dict(
    root=ROOT,
    source=SOURCE,
    registered_message=REGISTERED,
    step=STEP,
    run_stopped_at=49,
    target_steps=50,
    request=dataclasses.asdict(request),
    command=command,
    launch_sha256=hashlib.sha256(raw).hexdigest(),
    mode=str(export.run.mode),
    entrypoint=str(export.runtime.entrypoint),
    nodes=request.num_nodes,
    gpus_per_node=export_spec.allocated_gpus_per_node,
    memory="813GiB",
    priority="production",
    training_resume=False,
    source_checkpoint_writes=False,
)
if args.phase == "plan":
    (out / "plan.json").write_text(json.dumps(plan, indent=2, default=str) + "\n")
    print(json.dumps({k: plan[k] for k in ("root", "step", "nodes", "gpus_per_node", "mode", "training_resume")}))
    raise SystemExit(0)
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
policy = StoragePath(request.export_path) / f"global_step_{STEP}/policy"
assert not (policy / ".marinskyrl-model-manifest.json").exists(), "Reconcile an existing completed export"
env = dict(os.environ)
for name in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV"):
    env.pop(name, None)
env.update(approved)
env.setdefault("AWS_ACCESS_KEY_ID", approved["CW_KEY_ID"])
env.setdefault("AWS_SECRET_ACCESS_KEY", approved["CW_KEY_SECRET"])
receipt = {**plan, "attempt_est": datetime.now(ZoneInfo("America/New_York")).isoformat()}
(out / "attempt.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n")
with (out / "response.json").open("w") as output, (out / "submission.log").open("w") as errors:
    result = subprocess.run([sys.executable, *command[1:]], env=env, stdout=output, stderr=errors)
if result.returncode:
    raise RuntimeError("Export submission failed or is uncertain; reconcile before retry")
response = json.loads((out / "response.json").read_text())
assert response["state"] == "submitted" and response["iris_job_id"] == ROOT
receipt["accepted_est"] = datetime.now(ZoneInfo("America/New_York")).isoformat()
(out / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n")
print(json.dumps({k: receipt[k] for k in ("root", "source", "step", "accepted_est")}))
