# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Publish and submit the two registered, bounded sampling-scale qualification probes."""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from cloud.iris.iris_backend import _gpu_constraints, _gpu_multinode, _gpu_resources, config_task_environment
from cloud.iris.launch_config import load_launch_config
from cloud.iris.runtime_environment import IRIS_TASK_IMAGE, MARINSKYRL_ACTIVATION_FILE, RuntimeProfile, task_setup_script
from cloud.iris.submission import submission_client
from iris.cluster.types import Entrypoint, EnvironmentSpec
from iris.rpc import job_pb2
from marin.execution.lazy import materialized_config
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import SecretBehavior
from rigging.timing import Duration

from experiments.post_training.long_loop.mochi_layout import ROUTER_STRESS_MANIFEST, ROUTER_STRESS_SHA256
from experiments.post_training.long_loop.mochi_lr_steps import Arm, arm_graph, arm_round
from experiments.post_training.long_loop.sampling_scale_probe import case_config

HERE = Path("/Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count")
BASE = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-sampling-scale"
BATCH = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/lr-1e-4-ratio/2026.11.29.736/exports/dumped_data/global_step_17_training_input.pkl"
ACK = "0e5ff81819bb43f60b9fe127e0273c29"
POOL = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/validation-pool/2026.11.28.731"
p = argparse.ArgumentParser()
p.add_argument("kind", choices=["trainer", "rollout"])
p.add_argument("--phase", choices=["plan", "submit"], required=True)
a = p.parse_args()
source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
assert a.kind == "rollout"
root = "/benfeuer/mochi-sampling-scale-rollout-r2-20261130"
out = HERE / "sampling-scale-rollout-r2"
out.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("campaign_operator", HERE.parent / "launch-one-issue91.py")
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)
approved = ops.campaign_secret_environment()
os.environ.update(approved)
configure_coreweave_s3()
cases = {}
frozen = None
if a.phase == "submit":
    frozen = json.loads((out / "plan.json").read_text())
    assert frozen["source"] == source
for scale, arm, version in [
    (1, Arm.LR3_RATIO, "2026.11.30.0"),
    (2, Arm.LR3_RATIO_SCALE2, "2026.11.30.739"),
    (4, Arm.LR3_RATIO_SCALE4, "2026.11.30.740"),
]:
    if frozen is not None:
        record = frozen["cases"][str(scale)]
        raw = StoragePath(record["config_uri"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record["config_sha256"]
        (out / f"scale{scale}-launch.yaml").write_bytes(raw)
    else:
        round_spec = arm_round(arm, version, POOL)
        if scale == 1:
            round_spec = dataclasses.replace(round_spec, rl=dataclasses.replace(round_spec.rl, max_steps=50))
        training, _ = arm_graph(round_spec)
        rendered = materialized_config(training, round_spec.storage.output_prefix)
        raw = rendered.launch_config_yaml.encode()
        digest = hashlib.sha256(raw).hexdigest()
        uri = BASE + "/source-" + digest + ".yaml"
        local = out / f"scale{scale}-launch.yaml"
        local.write_bytes(raw)
        if a.phase == "plan":
            StoragePath(uri).write_bytes(raw)
        assert StoragePath(uri).read_bytes() == raw
        record = {
            "config_uri": uri,
            "config_sha256": digest,
            "max_sequence_length": 131072,
            "max_response_length": 98304,
            "replay_manifest_uri": ROUTER_STRESS_MANIFEST,
            "replay_manifest_sha256": ROUTER_STRESS_SHA256,
        }
    cfg = case_config(record, BASE + "/rollout-r2" + f"/scale{scale}")
    assert cfg.trainer.train_batch_size == 64 * scale and cfg.generator.n_samples_per_prompt == 8 * scale
    assert cfg.trainer.policy_mini_batch_size == 64 * scale and cfg.trainer.micro_train_batch_size_per_gpu == 1
    assert cfg.trainer.rollout_buffer.max_staleness_steps == 3
    cases[str(scale)] = record
raw = json.dumps(cases, sort_keys=True).encode()
cases_sha = hashlib.sha256(raw).hexdigest()
cases_uri = BASE + "/cases-" + cases_sha + ".json"
if a.phase == "plan":
    StoragePath(cases_uri).write_bytes(raw)
assert StoragePath(cases_uri).read_bytes() == raw
launch = load_launch_config(out / "scale1-launch.yaml")
replicas = 24 if a.kind == "trainer" else 20
timeout = 21600 if a.kind == "trainer" else 14400
argv = [
    "python",
    "-m",
    "experiments.post_training.long_loop.sampling_scale_probe",
    "--kind",
    a.kind,
    "--config-uri",
    cases["1"]["config_uri"],
    "--config-sha256",
    cases["1"]["config_sha256"],
    "--cases-uri",
    cases_uri,
    "--cases-sha256",
    cases_sha,
    "--output-prefix",
    BASE + "/rollout-r2",
    "--batch-uri",
    BATCH,
]
command = [
    "bash",
    "-lc",
    f"set -euo pipefail; source {shlex.quote(MARINSKYRL_ACTIVATION_FILE)}; cd /app; exec " + shlex.join(argv),
]
env = {k: v for k, v in config_task_environment(launch).items() if k not in approved}
env.update(
    GIT_COMMIT=source,
    OT_AGENT_RAY_LOG_SYNC="0",
    OT_AGENT_RAY_OBJECT_STORE_CAP_GIB="32",
    PYTHONPATH="/app:/app/vendor/skyrl:/app/vendor/skyrl/skyrl-train:/app/vendor/skyrl/skyrl-gym:/app/vendor/harbor/src",
)
plan = {
    "root": root,
    "source": source,
    "ack": ACK,
    "priority": "INTERACTIVE",
    "replicas": replicas,
    "gpus_per_task": 4,
    "cpu": 120,
    "memory": "813GiB",
    "disk": "2TB",
    "timeout": timeout,
    "task_image": IRIS_TASK_IMAGE,
    "command": command,
    "cases": cases,
    "cases_sha256": cases_sha,
    "cases_uri": cases_uri,
    "secret_names": sorted(approved),
    "env_names": sorted(env),
    "checkpoint_writes": False,
    "report_budget_bytes": 64 * 1024 * 1024,
    "storage_guard_exemption": "coordinator806:small reports/no checkpoints; training roots remain held",
}
if a.phase == "plan":
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    print(json.dumps({k: plan[k] for k in ["root", "source", "replicas", "priority", "timeout", "task_image"]}))
    raise SystemExit(0)
assert ACK != "PENDING", "Await coordinator registration"
assert json.loads((out / "plan.json").read_text()) == plan
assert not (out / "attempt.json").exists(), "Prior attempt: reconcile, do not retry"
if a.kind == "rollout":
    snapshot_spec = importlib.util.spec_from_file_location(
        "campaign_eval_ops", HERE.parent / "failover-evals/submit-eval.py"
    )
    snapshot_ops = importlib.util.module_from_spec(snapshot_spec)
    snapshot_spec.loader.exec_module(snapshot_ops)
    snapshot_ops.HERE = HERE / "sampling-scale-snapshot-protections"
    snapshot_ops.REGIONAL_BASE = BASE + "/snapshot-protections"
    registry = snapshot_ops.protections("rollout", "2026.11.30.0", ops, snapshot_ops.snapshot_cover())
    snapshot_ops.purge("rollout", "2026.11.30.0", registry)
    (out / "snapshot-registry.txt").write_text(registry)
r = subprocess.run(
    ["uv", "run", "--no-sync", "iris", "--cluster=cw-us-east-08a", "job", "list", "--prefix", root],
    capture_output=True,
    text=True,
    check=True,
)
assert "No jobs found." in r.stdout
(out / "absence.txt").write_text(r.stdout)
resources = _gpu_resources("GB200", 4, cpu=120, memory="813GiB", disk="2TB")
constraints = _gpu_constraints(resources.to_proto(), replicas=replicas, excluded_nvlink_domains=())
receipt = {**plan, "attempt_est": datetime.now(ZoneInfo("America/New_York")).isoformat()}
(out / "attempt.json").write_text(json.dumps(receipt, indent=2))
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
            secrets=approved,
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
        timeout=Duration.from_seconds(timeout),
    )
    assert str(job.job_id) == root
    receipt.update(job_id=str(job.job_id), accepted_est=datetime.now(ZoneInfo("America/New_York")).isoformat())
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print("Accepted", root)
