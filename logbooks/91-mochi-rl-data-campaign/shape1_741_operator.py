# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Plan or submit the registered Mochi ratio/staleness1 arm through its artifact main."""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

HERE = Path("/Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count")
ARM = "lr-3e-5-ratio-shape1"
VERSION = "2026.11.30.741"
ROOT = "/benfeuer/mochi-lr-3e-5-ratio-shape1-2026.11.30.741"
ACK = "409e680fbfc7f7485b1439f560e7fb06"
p = argparse.ArgumentParser()
p.add_argument("--phase", choices=["plan", "submit"], required=True)
a = p.parse_args()
out = HERE / "741-submission"
out.mkdir(exist_ok=True)
source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert source == "32a57b2fe6b6059d7fda3854e2e21188e90b969f", "Frozen launch source mismatch"
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
s = importlib.util.spec_from_file_location("campaign_eval_ops", HERE.parent / "failover-evals/submit-eval.py")
ops = importlib.util.module_from_spec(s)
s.loader.exec_module(ops)
ops.HERE = HERE / "early-eval-snapshots"
ops.REGIONAL_BASE = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-admission"
operator = ops.campaign_operator()
env = dict(os.environ)
env.update(operator.campaign_secret_environment())
env.update(DAYTONA_TARGET="us", GIT_COMMIT=source, RAYON_NUM_THREADS="2", OMP_NUM_THREADS="2")
for key in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV"):
    env.pop(key, None)
os.environ.update(env)
configure_coreweave_s3()
command = [
    sys.executable,
    "-m",
    "experiments.post_training.long_loop.mochi_lr_steps",
    "--arm",
    ARM,
    "--version",
    VERSION,
    "--validation-pool",
    "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/validation-pool/2026.11.28.731",
    "--coordinator-memory",
    "813GiB",
    "--validation-output",
    str(out / "native-launch"),
    "--daytona-target",
    "us",
]
if a.phase == "plan":
    with (out / "plan.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    (out / "plan-receipt.json").write_text(
        json.dumps({"source": source, "root": ROOT, "ack": ACK, "argv": command}, indent=2)
    )
    print("Native plan passed", source)
    raise SystemExit(0)
plan = json.loads((out / "plan-receipt.json").read_text())
assert ACK != "PENDING", "Await coordinator registration"
assert plan["source"] == source and plan["root"] == ROOT and plan["ack"] == ACK
assert not (out / "attempt.json").exists(), "Prior attempt exists: reconcile, do not retry"
# The maintained zone collector is the storage guard; no launch below15% or on stale samples.
query = """
SELECT observed_at,max(CASE WHEN metric='quota_bytes' THEN value_bytes END) AS quota,
sum(CASE WHEN metric='used_bytes' THEN value_bytes END) AS used
FROM "storage.usage" WHERE provider='coreweave' AND zone='US-EAST-08A'
GROUP BY observed_at HAVING max(CASE WHEN metric='quota_bytes' THEN value_bytes END) IS NOT NULL
ORDER BY observed_at DESC LIMIT 1
"""
r = subprocess.run(
    ["uv", "run", "--no-sync", "finelog", "query", "marin", "--format", "jsonl"],
    input=query,
    text=True,
    capture_output=True,
    check=True,
)
usage = json.loads(r.stdout.strip())
free = (usage["quota"] - usage["used"]) / usage["quota"]
assert free >= 0.15, usage
observed = datetime.fromisoformat(usage["observed_at"].replace("Z", "+00:00"))
if observed.tzinfo is None:
    observed = observed.replace(tzinfo=UTC)
assert (datetime.now(UTC) - observed).total_seconds() <= 5400, "Stale storage sample"
listing = subprocess.run(
    ["uv", "run", "--no-sync", "iris", "--cluster=cw-us-east-08a", "job", "list", "--prefix", ROOT],
    text=True,
    capture_output=True,
    check=True,
)
assert "No jobs found." in listing.stdout
(out / "absence.txt").write_text(listing.stdout)
registry = ops.protections(ARM, VERSION, operator, ops.snapshot_cover())
args = [*command, "--snapshot-reference-registry", registry, "--run"]
receipt = {
    "root": ROOT,
    "source": source,
    "ack": ACK,
    "argv": args,
    "registry": registry,
    "storage": usage,
    "attempt_est": datetime.now(ZoneInfo("America/New_York")).isoformat(),
}
(out / "attempt.json").write_text(json.dumps(receipt, indent=2))
with (out / "submission.log").open("w") as log:
    subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
receipt["accepted_est"] = datetime.now(ZoneInfo("America/New_York")).isoformat()
(out / "receipt.json").write_text(json.dumps(receipt, indent=2))
print("Submitted", ROOT)
