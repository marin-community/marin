#!/bin/bash
# Submit one blueprint pilot to the standard agentic runner on the rno2a deepseek teacher.
# Usage: proof.sh <pilot-key> <source> [attempt-suffix]
# A re-proof needs its own out-root: a finished shard short-circuits on the rows it already wrote.
set -euo pipefail
KEY="$1"
SOURCE="$2"
ATTEMPT="${3:-}"
ROOT="s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_blueprints"
cd /Users/benfeuer/Documents/marin-worktrees/seed-env-blueprints
uv run --no-sync iris --cluster=marin job run \
  --target-cluster cw-rno2a \
  --job-name "seed-env-proof-${KEY}${ATTEMPT}" \
  --cpu 8 --memory 32GB --disk 100GB --enable-extra-resources \
  --egress-policy egress_policy_cluster \
  --secret-behavior isolate \
  --secret-ref secret/tasks/users/me/daytona \
  --secret-ref secret/tasks/users/me/rl \
  --secret-ref secret/tasks/users/me/hf \
  --extra daytona --priority interactive \
  --description "Prove the ${KEY} blueprint on a small ${SOURCE} shard through the standard runner" \
  --no-wait -- \
  uv run --no-sync --with rdkit python experiments/seed_rollouts/agentic/runner.py \
    --manifest "${ROOT}/pilots/${KEY}/manifest.parquet" \
    --teacher deepseek-v4.1-flash-1214 \
    --region cw-rno2a \
    --endpoint /serve/teacher-deepseek \
    --concurrency 4 \
    --out-root "${ROOT}/proofs/${KEY}${ATTEMPT}" \
    --stream 0 \
    --max-shards 1
