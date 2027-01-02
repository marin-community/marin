#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run the agentic-tools proof shards through `python -m marin.rollouts.shards` on one teacher.

Resolves the teacher's in-cluster endpoint, writes a local EvaluationRunConfig with the standing
Together GLM-5.3-Flash judge, and runs every proof shard in parallel.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from iris.client.client import iris_ctx
from marin.rollouts.evaluation import JudgeIdentity
from marin.rollouts.shards import read_shard_manifest
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret

from experiments.seed_rollouts.agentic.runner import run_config
from experiments.seed_rollouts.agentic.teachers import teachers

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("agentic-tools-proof")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
DEFAULT_MANIFEST = f"{PREFIX}/agentic_tools/proof_manifest.parquet"
DEFAULT_OUT = f"{PREFIX}/agentic_tools/proof_r1"
TEACHER = "deepseek-v4.1-flash-1214"
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"


def _resolve_endpoint(prefix: str) -> str:
    client = iris_ctx().client
    instances = client.list_endpoint_instances(prefix)
    if not instances:
        raise RuntimeError(f"Endpoint {prefix} has no registered instances")
    addresses = [str(instance.address).rstrip("/") for instance in instances]
    for address in addresses:
        base = address if address.startswith("http") else f"http://{address}"
        try:
            with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as response:
                if response.status == 200:
                    return f"{base}/v1"
        except Exception as error:
            log.warning("Endpoint %s at %s not ready: %s", prefix, base, error)
    raise RuntimeError(f"Endpoint {prefix} instances are not answering: {addresses}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--out-root", default=DEFAULT_OUT)
    parser.add_argument("--teacher", default=TEACHER)
    parser.add_argument("--region", default="cw-rno2a")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--sources", nargs="*", default=(), help="Optional source names or substrings to run")
    args = parser.parse_args()
    configure_coreweave_s3()
    teacher = teachers()[args.teacher]
    config = run_config(teacher, org="data", concurrency=1)
    limits = config.limits.model_copy(update={"max_turns": 20, "max_total_tokens": 1_000_000})
    config = config.model_copy(
        update={
            "limits": limits,
            "judge": JudgeIdentity(
                deployment="together",
                default_model=JUDGE_MODEL,
                models={JUDGE_MODEL: JUDGE_MODEL},
            ),
        }
    )
    local_config = Path("/tmp/agentic_tools_proof_config.json")
    local_config.write_text(config.model_dump_json(indent=2))
    endpoint_prefix = teacher.endpoint_names(args.region)[0]
    solver_endpoint = _resolve_endpoint(endpoint_prefix)
    env = dict(os.environ)
    env["EVALUATION_SOLVER_ENDPOINT"] = solver_endpoint
    env["EVALUATION_SOLVER_API_KEY"] = "not-required"
    env["EVALUATION_JUDGE_ENDPOINT"] = "https://api.together.xyz/v1"
    env["EVALUATION_JUDGE_API_KEY"] = require_secret("TOGETHER_API_KEY")
    env["VERIFYIT_JUDGE_MODEL"] = JUDGE_MODEL
    shards = [row for row in read_shard_manifest(args.manifest) if row.teacher == args.teacher]
    if args.sources:
        shards = [row for row in shards if any(token in row.source for token in args.sources)]
    log.info("Running %d proof shards for %s at %s", len(shards), args.teacher, solver_endpoint)

    out_root = StoragePath(args.out_root)

    def run_one(shard) -> dict:
        out = str(out_root / shard.shard_id)
        cmd = [
            sys.executable,
            "-m",
            "marin.rollouts.shards",
            "--shard",
            shard.shard_id,
            "--manifest",
            args.manifest,
            "--corpus-root",
            f"{out}/corpora",
            "--archive-root",
            f"{out}/archives",
            "--rollout-parquet",
            f"{out}/rollouts.parquet",
            "--config",
            str(local_config),
        ]
        log.info("Starting %s: %s", shard.shard_id, " ".join(cmd))
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        log.info(
            "Finished %s rc=%d\nSTDOUT:\n%s\nSTDERR:\n%s",
            shard.shard_id,
            result.returncode,
            result.stdout[-4000:],
            result.stderr[-4000:],
        )
        return {"shard_id": shard.shard_id, "source": shard.source, "returncode": result.returncode}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(run_one, shards))
    (out_root / "proof_results.json").write_text(json.dumps(outcomes, indent=2, sort_keys=True))
    log.info("PROOF_DONE %s", outcomes)


if __name__ == "__main__":
    main()
