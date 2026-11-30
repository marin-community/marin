# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit registered, bounded trainer-only memory probes through the native Iris SDK."""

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

from experiments.post_training.long_loop.trainer_memory_probe_config import compiled_config

HERE = Path("/Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count")
SOURCE = "af2ba9e0f5e63de567eeaaee7b3932df16d3f234"
REGISTRATION = "e2986ab06c4e62b26a830e4cb9a4a24c"
BASE = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-maxlen"
MANIFEST = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-oom-shapes-r2/router-stress-manifest.json"
MANIFEST_SHA = "aa6b902f8b5ae11749a630d69120ab4ed4bd2d3f1d4d8896a13e6f8249cbd76a"
BATCH = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/lr-1e-4-ratio/2026.11.29.736/exports/dumped_data/global_step_17_training_input.pkl"
p = argparse.ArgumentParser()
p.add_argument("variant", choices=["base"])
p.add_argument("--phase", choices=["plan", "submit"], required=True)
a = p.parse_args()
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == SOURCE
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
root = "/benfeuer/mochi-maxlen-pp24-cp4-r2-20261130"
out = HERE / "maxlen-pp24-cp4-r2"
out.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("campaign_operator", HERE.parent / "launch-one-issue91.py")
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)
approved = ops.campaign_secret_environment()
os.environ.update(approved)
configure_coreweave_s3()
record = yaml.safe_load((HERE / "736-resolved-launch.yaml").read_text())
record = record["config"]
export = json.loads((HERE / "canonical-ratio-early-l10r15/plan.json").read_text())
policy = export["policy"]
manifest_sha = export["manifest_sha256"]
identity = "sha256:" + manifest_sha
assert hashlib.sha256((StoragePath(policy) / ".marinskyrl-model-manifest.json").read_bytes()).hexdigest() == manifest_sha
record["inputs"]["model"].update(uri=policy, identity=identity, local_path="/tmp/maxlen-pp24-model-metadata")
record["iris"]["allocation"]["num_nodes"] = 44
record["iris"]["role_topology"] = None
placement = record["skyrl"]["trainer"]["placement"]
placement["policy_num_nodes"] = 24
placement["ref_num_nodes"] = 24
record["skyrl"]["trainer"]["policy"]["megatron_config"]["pipeline_model_parallel_size"] = 24
for role in ["policy", "ref"]:
    if role in record["skyrl"]["trainer"]:
        record["skyrl"]["trainer"][role]["model"].update(
            source_uri=policy, source_identity=identity, revision=identity, path="/tmp/maxlen-pp24-model-metadata"
        )
raw = yaml.safe_dump(record, sort_keys=False).encode()
(HERE / "maxlen-pp24-source.yaml").write_bytes(raw)
digest = hashlib.sha256(raw).hexdigest()
config_uri = BASE + "/source-pp24-" + digest + ".yaml"
if a.phase == "plan":
    StoragePath(config_uri).write_bytes(raw)
assert StoragePath(config_uri).read_bytes() == raw
assert hashlib.sha256(StoragePath(MANIFEST).read_bytes()).hexdigest() == MANIFEST_SHA
cfg = load_launch_config(HERE / "maxlen-pp24-source.yaml")
probe = compiled_config(
    SimpleNamespace(
        config_uri=config_uri,
        config_sha256=digest,
        variant="baseline" if a.variant == "base" else "chunked",
        output_prefix=BASE + "/pp24-cp4-r2",
        max_sequence_length=131072,
        max_response_length=98304,
        replay_manifest_uri=MANIFEST,
        replay_manifest_sha256=MANIFEST_SHA,
    )
)
geometry = probe.trainer.policy.megatron_config
assert (
    geometry.pipeline_model_parallel_size == 24
    and geometry.context_parallel_size == 4
    and geometry.tensor_model_parallel_size == 1
)
assert probe.trainer.placement.policy_num_nodes == 24 and probe.trainer.placement.policy_num_gpus_per_node == 4
assert geometry.transformer_config_kwargs.grug_checkpoint_cpu_offload
args = [
    "python",
    "-m",
    "experiments.post_training.long_loop.trainer_memory_probe",
    "--config-uri",
    config_uri,
    "--config-sha256",
    digest,
    "--output-prefix",
    BASE + "/pp24-cp4-r2",
    "--variant",
    "baseline" if a.variant == "base" else "chunked",
    "--batch-uri",
    BATCH,
    "--max-sequence-length",
    "131072",
    "--max-response-length",
    "98304",
    "--replay-manifest-uri",
    MANIFEST,
    "--replay-manifest-sha256",
    MANIFEST_SHA,
]
command = [
    "bash",
    "-lc",
    f"set -euo pipefail; source {shlex.quote(MARINSKYRL_ACTIVATION_FILE)}; cd /app; exec " + shlex.join(args),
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
    replicas=24,
    gpus_per_task=4,
    cpu=120,
    memory="813GiB",
    disk="2TB",
    timeout_seconds=7200,
    task_image=IRIS_TASK_IMAGE,
    command=command,
    config_uri=config_uri,
    config_sha256=digest,
    replay_manifest_uri=MANIFEST,
    replay_manifest_sha256=MANIFEST_SHA,
    native_policy=None,
    model_policy=policy,
    model_manifest_sha256=manifest_sha,
    optimizer_initialization="fresh_then_warmed",
    batch_uri=BATCH,
    checkpoint_writes=False,
    temporary_local_state_snapshots=True,
    training=False,
    secret_names=list(secret_names),
    env_names=sorted(env),
    output_prefix=BASE + "/pp24-cp4-r2",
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
constraints = _gpu_constraints(resources.to_proto(), replicas=24, excluded_nvlink_domains=())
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
        coscheduling=_gpu_multinode("GB200", 4, 24),
        replicas=24,
        max_retries_failure=0,
        max_retries_preemption=0,
        max_task_failures=0,
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        timeout=Duration.from_seconds(7200),
    )
    assert str(job.job_id) == root
    receipt.update(job_id=str(job.job_id), accepted_est=datetime.now(ZoneInfo("America/New_York")).isoformat())
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ["root", "source", "accepted_est", "priority"]}))
