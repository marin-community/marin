# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit the registered sequential native optimizer reshard proof through Iris."""

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import yaml
from cloud.iris.iris_backend import _gpu_constraints, _gpu_multinode, _gpu_resources, config_task_environment
from cloud.iris.launch_config import load_launch_config
from cloud.iris.runtime_environment import IRIS_TASK_IMAGE, MARINSKYRL_ACTIVATION_FILE, RuntimeProfile, task_setup_script
from cloud.iris.submission import submission_client
from iris.cluster.types import Entrypoint, EnvironmentSpec
from iris.rpc import job_pb2
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import SecretBehavior
from rigging.timing import Duration

from experiments.post_training.long_loop.mochi_layout import ROUTER_STRESS_MANIFEST, ROUTER_STRESS_SHA256
from experiments.post_training.long_loop.optimizer_reshard_probe import probe_config

HERE = Path("/Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count")
SOURCE = "a4dcc8a65b8130a0318ad7ebd702153decfc66b9"
REGISTRATIONS = {
    "convert": "coordinator-user-ACK-20261130-r2",
    "roundtrip": "f791f2fed07e114d0f810bd9a2abac78",
}
BASE = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-reshard-72645"
NATIVE = "s3://marin-us-east-08a/tmp/ttl=14d/skyrl/marin/users/benfeuer/mochi-long-loop/rl-data-campaign/v2-mix-028/2026.11.28.726/checkpoints/global_step_45"
BATCH = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/rl-data-campaign/v2-mix-028/2026.11.28.726/exports/dumped_data/global_step_46_training_input.pkl"
CONVERTED = BASE + "/converted-r2/global_step_45"
p = argparse.ArgumentParser()
p.add_argument("stage", choices=["convert", "roundtrip"])
p.add_argument("--phase", choices=["plan", "submit"], required=True)
a = p.parse_args()
REGISTRATION = REGISTRATIONS[a.stage]
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == SOURCE
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
root = {
    "convert": "/benfeuer/mochi-optimizer-reshard-72645-pp24-r2-20261130",
    "roundtrip": "/benfeuer/mochi-optimizer-reshard-72645-roundtrip-pp16-20261130",
}[a.stage]
replicas = 24 if a.stage == "convert" else 16
out = HERE / ("optimizer-reshard-" + a.stage + "-r2")
out.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("campaign_operator", HERE.parent / "launch-one-issue91.py")
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)
approved = ops.campaign_secret_environment()
os.environ.update(approved)
configure_coreweave_s3()
record = yaml.safe_load((HERE / "726-original-resolved-launch.yaml").read_text())["config"]
raw = yaml.safe_dump(record, sort_keys=False).encode()
digest = hashlib.sha256(raw).hexdigest()
config_uri = BASE + "/source-" + digest + ".yaml"
if a.phase == "plan":
    StoragePath(config_uri).write_bytes(raw)
assert StoragePath(config_uri).read_bytes() == raw
common_sha = hashlib.sha256((HERE / "726-native45-common.pt").read_bytes()).hexdigest()
assert hashlib.sha256((StoragePath(NATIVE) / "policy/common.pt").read_bytes()).hexdigest() == common_sha
probe = probe_config(
    SimpleNamespace(
        config_uri=config_uri,
        config_sha256=digest,
        phase=a.stage,
        output_prefix=BASE + "/" + a.stage + "-r2",
        replay_manifest_uri=ROUTER_STRESS_MANIFEST,
        replay_manifest_sha256=ROUTER_STRESS_SHA256,
    )
)
assert probe.trainer.placement.policy_num_nodes == replicas
assert probe.trainer.policy.megatron_config.pipeline_model_parallel_size == replicas
assert probe.trainer.policy.megatron_config.memory_profile.enabled == (a.stage == "convert")
source_file = HERE / "726-reshard-submission-source.yaml"
source_file.write_bytes(raw)
cfg = load_launch_config(source_file)
args = [
    "python",
    "-m",
    "experiments.post_training.long_loop.optimizer_reshard_probe",
    "--config-uri",
    config_uri,
    "--config-sha256",
    digest,
    "--output-prefix",
    BASE + "/" + a.stage + "-r2",
    "--batch-uri",
    BATCH,
    "--replay-manifest-uri",
    ROUTER_STRESS_MANIFEST,
    "--replay-manifest-sha256",
    ROUTER_STRESS_SHA256,
    "--source-checkpoint",
    NATIVE,
    "--source-common-sha256",
    common_sha,
    "--converted-checkpoint",
    CONVERTED,
    "--step",
    "45",
    "--phase",
    a.stage,
]
if a.stage == "roundtrip":
    args += ["--conversion-receipt", BASE + "/convert-r2/receipt.json"]
    if a.phase == "submit":
        conversion = json.loads((StoragePath(BASE) / "convert-r2/receipt.json").read_text())
        assert conversion["passed"] and conversion["converted_checkpoint"] == CONVERTED
module = "experiments.post_training.long_loop.optimizer_reshard_probe"
import_check = "; ".join(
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
    + shlex.join(["python", "-c", import_check])
    + "; exec "
    + shlex.join(args),
]
env = {k: v for k, v in config_task_environment(cfg).items() if k not in approved}
env.update(
    GIT_COMMIT=SOURCE,
    PYTHONPATH="/app:/app/vendor/skyrl:/app/vendor/skyrl/skyrl-train:/app/vendor/skyrl/skyrl-gym:/app/vendor/harbor/src",
)
secret_names = ("CW_KEY_ID", "CW_KEY_SECRET", "HF_TOKEN", "WANDB_API_KEY")
plan = dict(
    root=root,
    source=SOURCE,
    registration=REGISTRATION,
    priority="INTERACTIVE",
    replicas=replicas,
    gpus_per_task=4,
    cpu=120,
    memory="813GiB",
    disk="2TB",
    timeout_seconds=10800,
    task_image=IRIS_TASK_IMAGE,
    command=command,
    native_import_preflight_before_checkpoint_io=True,
    config_uri=config_uri,
    config_sha256=digest,
    native_policy=NATIVE,
    converted_checkpoint=CONVERTED,
    source_common_sha256=common_sha,
    optimizer_initialization="full_native_45_restore",
    batch_uri=BATCH,
    checkpoint_writes=CONVERTED if a.stage == "convert" else None,
    temporary_local_state_snapshots=True,
    production_training=False,
    diagnostic_updates=1 if a.stage == "convert" else 2,
    secret_names=list(secret_names),
    env_names=sorted(env),
    output_prefix=BASE + "/" + a.stage + "-r2",
)
if a.phase == "plan":
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan))
    raise SystemExit(0)
if REGISTRATION == "PENDING":
    raise RuntimeError("Await exact-root watchdog registration")
assert json.loads((out / "plan.json").read_text()) == plan
if (out / "attempt.json").exists():
    raise RuntimeError("Attempt exists; reconcile before retry")
listing = subprocess.run(
    ["uv", "run", "--no-sync", "iris", "--cluster=cw-us-east-08a", "job", "list", "--prefix", root],
    text=True,
    capture_output=True,
    check=True,
)
assert "No jobs found." in listing.stdout
(out / "absence.txt").write_text(listing.stdout)
resources = _gpu_resources("GB200", 4, cpu=120, memory="813GiB", disk="2TB")
constraints = _gpu_constraints(resources.to_proto(), replicas=replicas, excluded_nvlink_domains=())
receipt = {**plan, "attempt_est": datetime.now(ZoneInfo("America/New_York")).isoformat()}
(out / "attempt.json").write_text(json.dumps(receipt, indent=2) + "\n")
with submission_client(str(Path.home() / ".config/marin/clusters/cw-us-east-08a.yaml"), None, None, Path.cwd()) as (
    client,
    pin,
):
    assert pin is None
    job = client.submit(
        entrypoint=Entrypoint.from_command(*command),
        name=root.rsplit("/", 1)[1],
        task_image=IRIS_TASK_IMAGE,
        container_profile="CONTAINER_PROFILE_PRIVILEGED",
        resources=resources,
        environment=EnvironmentSpec(
            env_vars=env,
            secrets={k: approved[k] for k in secret_names},
            secret_behavior=SecretBehavior.ISOLATE,
            extras=["gpu"],
            setup_scripts=[task_setup_script(RuntimeProfile.MEGATRON)],
        ),
        constraints=constraints or None,
        coscheduling=_gpu_multinode("GB200", 4, replicas),
        replicas=replicas,
        max_retries_failure=0,
        max_retries_preemption=0,
        max_task_failures=0,
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        timeout=Duration.from_seconds(10800),
    )
    assert str(job.job_id) == root
    receipt.update(job_id=str(job.job_id), accepted_est=datetime.now(ZoneInfo("America/New_York")).isoformat())
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ["root", "source", "accepted_est", "priority"]}))
